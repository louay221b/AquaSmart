"""V12B: retrospective leave-one-pond-out transfer, original DO replay, plaintext."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'correction_v11'))
import pond_twin as twin
import learning
from settings import read_json, write_json
r = learning.r
SOURCE = ROOT/'correction_v11'/'pond_twin_plan.json'
PROTOCOL = 'secfed-v12b-do-loso-prefix-1'
CAPS = (0, 5, 10, 25, 50, 100)
METHODS = ('persistence','donor_mean_change','fed_global','local_mean_change','local_snapshot','local_history','local_history_shared_scaler','fed_personalized')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_plan(source):
    original = read_json(source)
    if original['task'] != 'pond_twin' or len(original['sites']) != 8:
        raise ValueError('Expected original eight-pond DO plan')
    if [x['seed'] for x in original['runs']] != list(range(5)):
        raise ValueError('Expected five original seeds')
    if sum(x['train'] for x in original['sites'].values()) != 5554 or sum(x['test'] for x in original['sites'].values()) != 4891:
        raise ValueError('Unexpected original window totals')
    # Bind all original Python modules, not just the V12B runner.
    paths = sorted(p for p in ROOT.rglob('*.py') if '__pycache__' not in p.parts)
    return dict(protocol=PROTOCOL, source_sha256=sha(source), code_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths}, sites=sorted(original['sites']), seeds=list(range(5)), caps=list(CAPS), methods=list(METHODS), cutoff=original['cut2'], frozen_runs=original['runs'], notes=[
        'Historical replay on already inspected test calendar; exploratory, not independent confirmation.',
        'All seven donors use all their original training windows. The target is excluded from donor training and scaling.',
        'Target calibration uses the first n chronological scored training windows, identical across seeds; windows overlap. This is retrospective calibration at the common cutoff, not a real-time deployment or n independent hours.',
        'Persistence uses the current observed DO, even at zero labeled calibration windows; no target model is fitted at cap zero.',
        'Same test windows at all caps; all models predict the next-hour change in recorded DO units.',
        'Local ridge uses its own scaler; a donor-scaler ridge diagnostic controls preprocessing. Fixed alpha and SGD settings inherited from the original replay.',
        'Five seeds vary SGD order, not time calendars or target calibration prefix; no independent replication claim.',
        'Plaintext training and offline evaluation, not a cryptographic or isolated runtime campaign.'])


def scaler(xs):
    x = np.vstack(xs)
    if not len(x):
        raise ValueError('Empty scaler')
    return x.mean(0), x.std(0) + 1e-9 / twin.FEATURE_SCALE


def transform(x, scale):
    return (x-scale[0])/scale[1]


def donor_fit(raw, target, run):
    donors = {n:v for n,v in sorted(raw.items()) if n != target}
    if len(donors)<2 or target in donors:
        raise ValueError('Invalid donors')
    scale = scaler([v[0][0] for v in donors.values()])
    # No test arrays are passed to the training routine.
    sites = {}
    for n, (train, _) in donors.items():
        xy = (transform(train[0], scale),train[1]); sites[n]=(xy,xy)
    c = run['global_config']
    w = r.fedavg(sites, list(sites), c['alpha'], run['seed'], T=c['rounds'], lr=c['lr'], epochs=c['epochs'], mode='plain')['w']
    mean_change = float(np.concatenate([v[0][1] for v in donors.values()]).mean())
    return donors, scale, w, mean_change


def ridge(x, y, alpha, columns=None):
    if columns is not None:
        x = x[:,columns]
    z = np.c_[x,np.ones(len(y))]
    p = np.eye(z.shape[1]); p[-1,-1]=0
    return np.linalg.solve(z.T@z/len(y)+alpha*p, z.T@y/len(y))


def score(pred, y):
    e=np.asarray(pred)-y
    val=float(np.sqrt(np.mean(e*e)))
    if not np.isfinite(val):
        raise ValueError('Nonfinite RMSE')
    return val


def fit_target(raw,target,run):
    donors, shared, w, mean = donor_fit(raw,target,run)
    (x,y),(xt,yt)=raw[target]
    if len(y)<max(CAPS):
        raise ValueError('Target has fewer training windows than largest cap')
    xst=transform(xt,shared)
    base={'persistence':score(0.,yt),'donor_mean_change':score(mean,yt),'fed_global':score(r.pred(w,xst),yt)}
    out=[]
    for cap in CAPS:
        vals=dict.fromkeys(METHODS); vals.update(base)
        if cap:
            xc,yc=x[:cap],y[:cap]
            # Same local standardization convention as the replay ridge baseline.
            local=(xc.mean(0), np.where(xc.std(0)==0,1.,xc.std(0)))
            xl,xlt=transform(xc,local),transform(xt,local)
            xs=transform(xc,shared)
            alpha=run['global_config']['alpha']
            cols=[0,3]
            pc=run['sgd_config']
            # Deterministic local RNG, fixed across caps, target-specific original index.
            rng=np.random.default_rng(np.random.SeedSequence([run['seed'], sorted(raw).index(target),913]))
            personal=r.local_train(xs,yc,w,pc['alpha'],rng,epochs=pc['epochs'],lr=pc['lr'])
            vals.update(local_mean_change=score(yc.mean(),yt),
                        local_snapshot=score(r.pred(ridge(xl,yc,alpha,cols),xlt[:,cols]),yt),
                        local_history=score(r.pred(ridge(xl,yc,alpha),xlt),yt),
                        local_history_shared_scaler=score(r.pred(ridge(xs,yc,alpha),xst),yt),
                        fed_personalized=score(r.pred(personal,xst),yt))
        out.append(dict(target=target,seed=run['seed'],cap=cap,donors=list(donors),donor_train_windows=sum(len(v[0][1]) for v in donors.values()),target_train_windows=cap,test_windows=len(yt),rmse=vals))
    return out


def summarize(records):
    result=[]
    for cap in CAPS:
        rows=[v for v in records if v['cap']==cap]
        if not rows: continue
        d={'cap':cap,'site_seed_pairs':len(rows)}
        for m in METHODS:
            rs=[v for v in rows if v['rmse'][m] is not None]
            d[m+'_macro_rmse']=float(np.mean([v['rmse'][m] for v in rs])) if rs else None
            # Pooled micro per seed, then mean across seeds, not a claim of independent windows.
            seeds=sorted({v['seed'] for v in rs}); micro=[]
            for s in seeds:
                group=[v for v in rs if v['seed']==s]
                micro.append(np.sqrt(sum(v['test_windows']*v['rmse'][m]**2 for v in group)/sum(v['test_windows'] for v in group)))
            d[m+'_micro_rmse']=float(np.mean(micro)) if micro else None
        for method,baseline in [('fed_global','persistence'),('fed_global','donor_mean_change'),('fed_personalized','local_history'),('fed_personalized','local_history_shared_scaler'),('fed_personalized','persistence'),('fed_personalized','fed_global')]:
            pairs=[(v['rmse'][method],v['rmse'][baseline]) for v in rows if v['rmse'][method] is not None and v['rmse'][baseline] is not None]
            k=method+'_vs_'+baseline
            if pairs:
                a,b=np.array(pairs).T
                d[k+'_wins']=int(np.sum(a<b)); d[k+'_ties']=int(np.sum(a==b)); d[k+'_losses']=int(np.sum(a>b)); d[k+'_mean_gain']=float(np.mean(b-a)); d[k+'_relative_gain_pct']=float(100*(b.mean()-a.mean())/b.mean()) if b.mean()>0 else None
            else:
                for suffix in ('wins','ties','losses','mean_gain','relative_gain_pct'): d[k+'_'+suffix]=None
        result.append(d)
    return result


def original_control(raw, runs):
    """Reconstruct original full-cohort plaintext verifier with unchanged functions."""
    names=list(sorted(raw)); scale=scaler([raw[n][0][0] for n in names]); sites={n:learning.normalize(raw[n],scale) for n in names}; n_test=sum(len(v[1][1]) for v in sites.values()); records=[]
    for run in runs:
        c=run['global_config']; w=r.fedavg(sites,names,c['alpha'],run['seed'],T=c['rounds'],lr=c['lr'],epochs=c['epochs'],mode='plain')['w']
        stats=np.sum([twin.test_contribution(sites[n],w,learning.personalize(sites[n],n,names,w,run),len(names),n_test,c['alpha']) for n in names],axis=0)
        micro,macro=np.split(stats,2)
        records.append({'seed':run['seed'],'scores':{m:{'micro':float(np.sqrt(micro[i])),'macro':float(macro[i])} for i,m in enumerate(twin.METHODS)}})
    averages={m:{k:float(np.mean([v['scores'][m][k] for v in records])) for k in ('micro','macro')} for m in twin.METHODS}
    return {'records':records,'means':averages,'note':'Computed from original plaintext reconstruction; compare with manuscript table 8 before interpreting transfer results.'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=('freeze','test'),required=True)
    ap.add_argument('--dataset-dir',type=Path)
    ap.add_argument('--output-dir',type=Path,default=Path('transfer_v12b_results'))
    ap.add_argument('--plan-sha256')
    ap.add_argument('--accept-retrospective-test',action='store_true')
    args=ap.parse_args(); plan=make_plan(SOURCE); out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    pp=out/'v12b_plan.json'; jp=out/'v12b_results.json'; cp=out/'v12b_summary.csv'; control_path=out/'v12b_original_control.json'
    if args.phase=='freeze':
        write_json(pp,plan); print('FROZEN PLAN:',pp,'\nSHA256:',sha(pp)); return
    if not args.dataset_dir or not args.plan_sha256 or not args.accept_retrospective_test:
        ap.error('test requires --dataset-dir --plan-sha256 --accept-retrospective-test')
    if sha(pp)!=args.plan_sha256 or read_json(pp)!=plan: raise ValueError('Frozen plan or source/code mismatch')
    if any(p.exists() for p in (jp,cp,control_path)): raise FileExistsError('Choose a fresh output folder')
    source=read_json(SOURCE)
    raw={n:twin.load_site(args.dataset_dir/f'{n}.csv',source,n) for n in plan['sites']}
    print('Verified original CSV fingerprints and window counts:',sum(len(v[0][1]) for v in raw.values()),sum(len(v[1][1]) for v in raw.values()),flush=True)
    control=original_control(raw,plan['frozen_runs']); write_json(control_path,control)
    print('Original replay means:',control['means'],flush=True)
    records=[]
    for run in plan['frozen_runs']:
        for target in plan['sites']:
            records.extend(fit_target(raw,target,run)); print(f"Seed {run['seed']} target {target}: completed {len(records)}/240 scenarios",flush=True)
    if len(records)!=240 or len({(v['seed'],v['target'],v['cap']) for v in records})!=240: raise AssertionError('Incomplete or duplicate scenarios')
    summary=summarize(records)
    write_json(jp,dict(protocol=PROTOCOL,plan_sha256=sha(pp),records=records,summary=summary,notes=plan['notes']))
    with cp.open('x',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print('SAVED:',jp,cp,control_path,flush=True)

if __name__=='__main__': main()
