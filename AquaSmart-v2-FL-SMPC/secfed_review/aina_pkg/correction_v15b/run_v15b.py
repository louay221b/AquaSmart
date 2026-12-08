"""V15B: frozen exact V15A EB cohort, isolated V14 transport, trusted offline preparation."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, pickle, platform, sys, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from eb_math import plain, PHASES, CAPS
from eb_lab import run_lab
HERE=Path(__file__).resolve().parent; REF=HERE/'reference'; TOL=1e-7

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n'); tmp.replace(p)
def plan(full):
    r=pd.read_csv(REF/'secure_lifecycle_results_fix.csv'); pairs=[{'target':str(x.target),'seed':int(x.seed)} for x in r.itertuples()]
    if len(pairs)!=45 or len({(x['target'],x['seed']) for x in pairs})!=45: raise ValueError('Bad reference coverage')
    if not full: pairs=[x for x in pairs if x['seed']==0][:2]
    files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.json') and '__pycache__' not in p.parts]
    return dict(protocol='secfed-v15b-eb-fixed-roster-1',full=full,source_sha256={p.relative_to(HERE).as_posix():sha(p) for p in sorted(files)},fits=pairs,phases=[list(x) for x in PHASES],scale=10**12,tolerance=TOL,policy='V15A secure_lifecycle_fix sampling, fixed alpha 0.1 for predictions, LOSO reported separately, R1 divided by public total N, isolated target evaluation, trusted preparer, honest noncolluding sites and passive coordinator, fixed roster.')

def load_cache(path):
    # This must be the locally generated V15A cache, never an untrusted pickle.
    good,data=pickle.load(path.open('rb')); cov=pd.read_csv(REF/'cache_coverage.csv'); sites=sorted(cov.site.unique())
    if list(good)!=sites or len(cov)!=360 or cov.duplicated(['site','month']).any(): raise ValueError('Cache sites mismatch')
    for row in cov.itertuples():
        a=data[row.site,int(row.month)-1]
        if a.shape!=(row.rows,8) or not np.isfinite(a).all() or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=row.array_sha256: raise ValueError(f'Cache mismatch: {row.site} month {row.month}')
    return good,data

def sample(good,data,target,seed):
    rg=np.random.default_rng(seed*7+good.index(target))
    def samp(s,n):
        a=np.vstack([data[s,m] for m in range(12)]); return a[rg.choice(len(a),min(n,len(a)),replace=False)]
    rows={s:samp(s,3000) for s in good if s!=target}; test=np.vstack([data[target,m] for m in range(12,24)]); prefix=samp(target,100)
    return rows,prefix,test

def compare(p,s,reference):
    diffs={k:float(np.max(np.abs(np.asarray(p[k])-np.asarray(s[k])))) for k in ('mean','sd','model','prior_center','prior_diag','noise','loso_scores')}
    scores={str(n):dict(plain=p['target_scores'][str(n)],secure=s['target_scores'][str(n)],v15a=float(reference[f'rm{n}_plain']),delta=abs(p['target_scores'][str(n)]-s['target_scores'][str(n)]),reference_delta=abs(p['target_scores'][str(n)]-float(reference[f'rm{n}_plain']))) for n in CAPS}
    passed=bool(p['alpha']==s['alpha']==.01 and all(v<=TOL for v in diffs.values()) and all(max(r['delta'],r['reference_delta'])<=TOL for r in scores.values()))
    return dict(parameter_differences=diffs,scores=scores,same_alpha=p['alpha']==s['alpha'],equivalence=passed)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['freeze','run'],required=True); ap.add_argument('--full',action='store_true'); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--cache',type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15b_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise SystemExit('Existing plan: choose new output directory')
        write(pp,plan(a.full)); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not a.cache or not a.plan_sha256 or not pp.is_file(): ap.error('run requires frozen plan, --cache and --plan-sha256')
    p=json.loads(pp.read_text());
    if sha(pp)!=a.plan_sha256 or p!=plan(p['full']): raise SystemExit('Plan or source mismatch')
    if not shutil.which('bwrap'): raise SystemExit('Bubblewrap required: no non-isolated CLI fallback')
    if (out/'status.json').exists(): raise SystemExit('Existing run: use new output directory')
    good,data=load_cache(a.cache); print('CACHE VERIFIED: 360 blocks',flush=True)
    import cryptography
    write(out/'environment.json',dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,cryptography=cryptography.__version__,platform=platform.platform(),bwrap=shutil.which('bwrap')))
    ref=pd.read_csv(REF/'secure_lifecycle_results_fix.csv').set_index(['target','seed']); cp=out/'checkpoints'; cp.mkdir(); results=[]; summary=[]
    try:
        for f in p['fits']:
            t,seed=f['target'],f['seed']; rows,prefix,test=sample(good,data,t,seed); public=dict(target=t,seed=seed,counts={k:len(v) for k,v in rows.items()},config={'rounds':5,'alpha':.1},dimension=7)
            expected=plain(rows,prefix,test); s=run_lab(public,rows,prefix,{'all':test},a.timeout,isolated=True); c=compare(expected,s,ref.loc[t,seed]); rounds=s['rounds']; transcripts=[r['transcript_sha256'] for r in rounds]
            if len(rounds)!=5 or [r['phase'] for r in rounds]!=[k for k,d in PHASES] or len(set(transcripts))!=5 or any(r['n_masked_uploads']!=14 for r in rounds) or s['tls_versions']!=['TLSv1.3'] or not s['isolated']: raise ValueError('Protocol evidence mismatch')
            record=dict(fit=f,plan_sha256=a.plan_sha256,public=public,plain=expected,secure=s,comparison=c); write(cp/f'{t}_{seed}.json',record); results.append(record)
            row=dict(target=t,seed=seed,equivalence=c['equivalence'],max_parameter_difference=max(c['parameter_differences'].values()),max_rmse_difference=max(x['delta'] for x in c['scores'].values()),max_reference_difference=max(x['reference_delta'] for x in c['scores'].values()),alpha=s['alpha'],operations=len(rounds),masked_contributions=sum(x['n_masked_uploads'] for x in rounds),frame_bytes=sum(x['frame_bytes'] for x in rounds),secure_wall_sec=s['secure_wall_sec'],provision_wall_sec=s['provision_wall_sec']); summary.append(row); pd.DataFrame(summary).to_csv(out/'summary.csv',index=False); print(t,seed,'equivalence=',c['equivalence'],'RMSE delta=',row['max_rmse_difference'],'reference delta=',row['max_reference_difference'],flush=True)
            if not c['equivalence']: raise ValueError('Numerical comparison failed; checkpoint retained')
        tr=[r['transcript_sha256'] for x in results for r in x['secure']['rounds']]; assert len(set(tr))==len(tr)
        write(out/'status.json',dict(status='complete',fits=len(results),operations=len(tr),masked_contributions=sum(x['masked_contributions'] for x in summary),all_equivalent=True,frame_bytes=sum(x['frame_bytes'] for x in summary)))
    except Exception as e:
        write(out/'status.json',dict(status='failed',completed=len(results),error=str(e))); raise
    print('SAVED',out,flush=True)
if __name__=='__main__': main()
