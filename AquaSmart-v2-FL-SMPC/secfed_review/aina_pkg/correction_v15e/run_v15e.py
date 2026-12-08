"""V15E: full-row predictive robustness (plaintext, not a new SMPC benchmark)."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,json,sys,platform,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from data import HERE,SITES,sha,verify_raw,prepare,load_full,load_sample
from model import raw,release,cold,dynamic,SCENARIOS
FOLDS=[dict(name='2016_to_2017',train=list(range(12)),test=list(range(12,24))),dict(name='rolling_2016_04_to_2017_04',train=list(range(3,15)),test=list(range(15,24)))]
TOL=1e-7

def write(p,d):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n'); t.replace(p)
def plan(full):
    files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.csv') and '__pycache__' not in p.parts]
    return dict(protocol='secfed-v15e-full-row-robustness-v1',full=full,targets=SITES if full else SITES[:2],seeds=list(range(5)) if full else [0],folds=FOLDS,scenarios=list(SCENARIOS),local_labels=[20,100],cold_caps=[0,5,10,20,50,100],source_sha256={str(p.relative_to(HERE)):sha(p) for p in sorted(files)},tolerance=TOL,scope='Plaintext predictive experiment only. All eligible positive electric observations 2016-17, original seven features, exact full-row scoring, two overlapping chronological folds reported separately, target excluded from donor statistics. Same V15C clipped dynamic regional model; static EB/Ridge/FedAvg unclipped with same donor scaler. FedAvg deterministic full-batch 40 rounds, 3 steps, not V14 minibatch. Synthetic shift starts sixth evaluation month, no real event annotation. Historical target labels for cold-start, monthly labels acquired after predicting for dynamics. Site-level bootstrap descriptive, not independent months/seeds. No security claim for full-row experiment.')
def prepare_cache(dataset,work):
    rawcheck=verify_raw(dataset)
    cp=work/'cache_manifest.json'
    if cp.is_file():
        meta=json.loads(cp.read_text())
        if meta['raw']!=rawcheck or meta['loader_sha256']!=sha(HERE/'data.py'): raise ValueError('Stale full cache')
        return meta,load_full(work,meta['coverage'])
    if work.exists(): raise ValueError('Incomplete full cache directory. Choose a new work-dir; do not delete the V15A cache.')
    cov,audit=prepare(dataset,work); meta=dict(raw=rawcheck,loader_sha256=sha(HERE/'data.py'),coverage=cov,audit=audit); write(cp,meta); return meta,load_full(work,cov)
def compare_reference(frames,tgt,seeds):
    report={}; mapping={'none':0.,'abrupt_0.3':.3,'abrupt_1':1.}
    for kind,rows in zip(('rmse','monitor','cover'),frames):
        ref=pd.read_csv(HERE/'reference'/f'ss2_{kind}.csv'); ref=ref[(ref.target==tgt)&ref.seed.isin(seeds)]; x=pd.DataFrame(rows); x=x[x.scenario.isin(mapping)].copy(); x['delta']=x.scenario.map(mapping); name='method' if kind=='rmse' else 'variant'; keys=['target','seed','nlab','delta','month',name]; x=x[x[name].isin(ref[name].unique())]; x=x.set_index(keys).sort_index(); ref=ref.set_index(keys).sort_index()
        if not x.index.equals(ref.index) or not x.index.is_unique: raise ValueError('Reference index mismatch '+kind)
        cols={'rmse':['rmse'],'monitor':['z','alarm'],'cover':['cover','width']}[kind]; d={c:float(np.max(np.abs(x[c].to_numpy(float)-ref[c].to_numpy(float)))) for c in cols}; report[kind]=dict(rows=len(x),max_difference=d,equivalent=max(d.values())<=TOL)
    return report

def stats(frame,groups,method,proposed,comparators):
    rows=[]; rng=np.random.default_rng(20261128)
    # Pair per-site mean of all its seed/month scores. Bootstrap sites within each fold.
    site=frame.groupby([*groups,'target',method],as_index=False).rmse.mean()
    for key,g in site.groupby(groups):
        if not isinstance(key,tuple): key=(key,)
        w=g.pivot(index='target',columns=method,values='rmse')
        for base in comparators:
            if proposed not in w or base not in w: continue
            p=w[[proposed,base]].dropna(); d=(p[base]-p[proposed]).to_numpy(); n=len(d)
            if not n: continue
            bs=d[rng.integers(0,n,(5000,n))].mean(1); lo,hi=np.quantile(bs,[.025,.975]); rows.append(dict(**dict(zip(groups,key)),proposed=proposed,baseline=base,sites=n,proposed_rmse=float(p[proposed].mean()),baseline_rmse=float(p[base].mean()),relative_gain=float(1-p[proposed].mean()/p[base].mean()),paired_delta=float(d.mean()),wins=int((d>0).sum()),ci_low=float(lo),ci_high=float(hi)))
    return rows

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['freeze','run'],required=True); ap.add_argument('--full',action='store_true'); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--sample-cache',type=Path); ap.add_argument('--work-dir',type=Path); ap.add_argument('--plan-sha256'); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15e_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise ValueError('Choose fresh output directory')
        write(pp,plan(a.full)); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not all((a.dataset_dir,a.sample_cache,a.work_dir,a.plan_sha256)): ap.error('run requires dataset, sample cache, work dir, hash')
    p=json.loads(pp.read_text());
    if sha(pp)!=a.plan_sha256 or p!=plan(p['full']): raise ValueError('Frozen plan mismatch')
    if (out/'status.json').exists() or (out/'checkpoints').exists(): raise ValueError('Existing run; choose fresh output dir')
    work=a.work_dir.resolve();
    if out==work or out in work.parents or work in out.parents: raise ValueError('Separate raw cache and outputs')
    write(out/'environment.json',dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform()))
    sample,sc=load_sample(a.sample_cache); meta,full=prepare_cache(a.dataset_dir,work); write(out/'raw_data_check.json',meta['raw']); write(out/'eligibility_audit.json',meta['audit']); pd.DataFrame(meta['coverage']).to_csv(out/'full_coverage.csv',index=False); sc.to_csv(out/'sample_coverage.csv',index=False); print('FULL CACHE',sum(r['rows'] for r in meta['coverage']),'rows,',len(full),'blocks',flush=True)
    ck=out/'checkpoints'; ck.mkdir(); all_rows={k:[] for k in ('cold','rmse','monitor','cover')}; references=[]; commissioning=[]
    try:
        for mode,data in [('sample',sample),('full',full)]:
            raws={k:raw(data[k]) for k in full}; print('MOMENTS',mode,flush=True)
            for fold in p['folds']:
                train,test=fold['train'],fold['test']; fname=fold['name']; assert max(train)<min(test)
                for tgt in p['targets']:
                    start=time.perf_counter(); donors=[s for s in SITES if s!=tgt]; hp,stat=release(data,raws,donors,train); c=cold(data,raws,tgt,train,test,hp,stat,p['seeds']); dyn=dynamic(data,raws,tgt,test,hp,p['seeds'],SITES.index(tgt)); frames=dict(zip(('cold','rmse','monitor','cover'),[c,*dyn]));
                    if mode=='sample' and fold==FOLDS[0]:
                        ref=compare_reference(dyn,tgt,p['seeds']); references.append(dict(target=tgt,comparison=ref)); write(out/'sample_replay.json',references)
                        if not all(r['equivalent'] for r in ref.values()): raise ValueError('Sample replay mismatch: '+tgt)
                    rec=dict(mode=mode,fold=fname,target=tgt,donors=len(donors),donor_rows=sum(len(data[s,m]) for s in donors for m in train),test_rows=sum(len(data[tgt,m]) for m in test),hp=hp,fedavg_lr=stat['fedavg_lr'],fedavg_donor_objective=stat['fedavg_donor_objective'],ridge_donor_objective=stat['ridge_donor_objective'],wall_sec=time.perf_counter()-start)
                    commissioning.append(rec); write(ck/f'{mode}_{fname}_{tgt}.json',rec)
                    for k,v in frames.items():
                        v=[dict(mode=mode,fold=fname,**r) for r in v]; all_rows[k].extend(v); pd.DataFrame(v).to_csv(ck/f'{mode}_{fname}_{tgt}_{k}.csv',index=False)
                    print(mode,fname,tgt,'donor rows',rec['donor_rows'],'test rows',rec['test_rows'],'sec',round(rec['wall_sec'],2),flush=True)
        df={k:pd.DataFrame(v) for k,v in all_rows.items()}
        for k,v in df.items():
            keys=['mode','fold','target','seed']+(['n','method'] if k=='cold' else ['nlab','scenario','month','method' if k=='rmse' else 'variant'])
            if v.duplicated(keys).any() or v.isna().any().any(): raise ValueError('Invalid result '+k)
            v.to_csv(out/f'{k}.csv',index=False)
        cg=['mode','fold','n']; dg=['mode','fold','scenario','nlab']; cold_base=['Regional ridge','FedAvg full-batch','Local ridge','Local ridge tuned','Proximal tuned']; dyn_base=[x for x in df['rmse'].method.unique() if x!='KF-site']; pd.DataFrame(stats(df['cold'],cg,'method','EB-diag',cold_base)).to_csv(out/'cold_paired.csv',index=False); pd.DataFrame(stats(df['rmse'],dg,'method','KF-site',dyn_base)).to_csv(out/'dynamic_paired.csv',index=False)
        df['cold'].groupby([*cg,'method']).rmse.mean().reset_index().to_csv(out/'cold_means.csv',index=False); df['rmse'].groupby([*dg,'method']).rmse.mean().reset_index().to_csv(out/'dynamic_means.csv',index=False); df['cover'].groupby([*dg,'variant'])[['cover','width','mae']].mean().reset_index().to_csv(out/'calibration_means.csv',index=False)
        fa=df['monitor'].groupby(['mode','fold','scenario','target','seed','nlab','variant']).alarm.any().reset_index(); fa.groupby(['mode','fold','scenario','target','nlab','variant']).alarm.mean().reset_index().to_csv(out/'monitor_by_site.csv',index=False)
        write(out/'commissioning.json',commissioning); write(out/'status.json',dict(status='complete',full=p['full'],plan_sha256=a.plan_sha256,full_rows=sum(r['rows'] for r in meta['coverage']),sample_rows=int(sc.rows.sum()),blocks=len(full),commissioning=len(commissioning),sample_replay_targets=len(references),sample_replay_pass=True,rows={k:len(v) for k,v in df.items()},secure_operations=0)); print('SAVED',out,flush=True)
    except Exception as e:
        write(out/'status.json',dict(status='failed',completed=len(commissioning),error=str(e))); raise
if __name__=='__main__': main()
