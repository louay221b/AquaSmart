"""Evaluate the supervisor's existing adaptive proximal rule under frozen V13/V12C protocols."""
from __future__ import annotations
import argparse, json, sys, math
from itertools import product
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'correction_v13_weight')); import run_weight as w
v=w.v
import numpy as np
import pandas as pd
LMAX=(.01,.1,1.,10.,100.,1000.); N0=(5,20,50,200); GRID=tuple(product(LMAX,N0)); EPS=1e-8
METHODS=('donor_mean','fed_global','local_mean','local_ridge','local_ridge_shared','fed_sgd','prox_fixed','adaptive_rule')
TOL=1e-5

def canon(x): return json.loads(json.dumps(x))
def folds(dataset): return w.FOLDS if dataset=='weight' else v.FOLDS['bdg2']
def key(r): return (r['fold'],r['target'],r['seed'],r['cap'])
def prefix(dataset): return 'v13_weight' if dataset=='weight' else 'v12c'
def source_plan(dataset): return w.plan() if dataset=='weight' else v.plan('bdg2')

def prox(Z,y,anchor,alpha,lam):
    # Algebra identical to twin_adaptive.py; intercept unpenalized by Ridge,
    # but included in the proximal penalty.
    return v.ridge(Z[:,:-1],y,alpha,anchor,lam)
def compatibility(Z,y,anchor,alpha):
    n=len(y)
    if n<2: raise ValueError('LOO requires at least two local observations')
    e=[]
    for i in range(n):
        m=np.arange(n)!=i
        t=prox(Z[m],y[m],anchor,alpha,0.)
        e.append(float(Z[i]@t-y[i]))
    loo=float(np.mean(np.square(e))); regional=float(np.mean((Z@anchor-y)**2))
    d=max(0.,(regional-loo)/(loo+EPS))
    return d,regional,loo

def lam_rule(n,d,lmax,n0): return lmax/((1+n/n0)*(1+d))
def design(rows,g,alpha):
    anchor,sc=g[:2]; x,y=v.xy(rows,sc); Z=np.c_[x,np.ones(len(y))]
    return Z,y,compatibility(Z,y,anchor,alpha)

def read_reference(dataset,ref):
    pre=prefix(dataset); pp=ref/(pre+'_plan.json'); plan=v.read(pp)
    if plan!=canon(source_plan(dataset)): raise ValueError('Reference source/plan mismatch')
    ph=v.sha(pp); cov=v.read(ref/'coverage.json'); rp=ref/(pre+'_results.json'); result=v.read(rp)
    if result['plan_sha256']!=ph or result['coverage']!=cov: raise ValueError('Reference coverage mismatch')
    records={key(r):r for r in result['records']}
    if len(records)!=len(result['records']): raise ValueError('Duplicate reference scenario')
    checkpoints={}; hashes={}; seen=set()
    for info in cov:
        if not info['eligible']: continue
        f,t=info['fold'],info['target']; cp=ref/'checkpoints'/f'fold{f}_{t}.json'; c=v.read(cp)
        caps=info['caps'] if dataset=='weight' else list(v.CAPS)
        actual={key(r) for r in c['records']}; expected={(f,t,s,n) for s in v.SEEDS for n in caps if info['outer_train']>=n}
        if c['plan_sha256']!=ph or c['info']!=info or actual!=expected or seen&actual or len(actual)!=len(c['records']): raise ValueError('Reference checkpoint coverage mismatch')
        for r in c['records']:
            if {k:x for k,x in r.items() if k!='daily'}!=records[key(r)]: raise ValueError('Reference checkpoint score mismatch')
        seen|=actual; checkpoints[(f,t)]=c; hashes[cp.name]=v.sha(cp)
    if seen!=set(records): raise ValueError('Incomplete reference checkpoints')
    return dict(plan=plan,coverage=cov,checkpoints=checkpoints,plan_sha256=ph,results_sha256=v.sha(rp),coverage_sha256=v.sha(ref/'coverage.json'),checkpoint_hashes=hashes)

def freeze(dataset,ref):
    r=read_reference(dataset,ref)
    return dict(protocol='secfed-v13-supervisor-adaptive-rolling-1',dataset=dataset,reference_plan_sha256=r['plan_sha256'],reference_results_sha256=r['results_sha256'],reference_coverage_sha256=r['coverage_sha256'],reference_checkpoint_hashes=r['checkpoint_hashes'],source_hashes={p.relative_to(ROOT).as_posix():v.sha(p) for p in (Path(__file__),HERE/'reference/twin_adaptive_original.py')},grid=[list(x) for x in GRID],eps=EPS,tolerance=TOL,scenario_count=sum(len(c['records']) for c in r['checkpoints'].values()),positive_scenarios=sum(x['cap']>0 for c in r['checkpoints'].values() for x in c['records']),rules=['Original supervisor lambda rule, LMAX and N0 grids, local LOO compatibility; no model selector or new algorithm.','Use exact frozen outer global configuration, donors, seeds, target chronological prefix, calendar and donor scaler from V13 Weight or V12C BDG2. Baseline RMSE replay required before comparing.','Ridge alpha equals frozen global alpha, as in existing fixed proximal comparator; differs from original exploratory supervisor script local_common alpha. Intercept unregularized by Ridge but proximal penalty includes intercept.','Tune (lmax,n0) on seed-0 donor-only pseudo-targets from the frozen reference, using their inner chronological prefixes and later validation period. Use same original grid and mean RMSE across eligible proxy-cap pairs (no target labels). For weight use all eligible proxies per cap; for BDG2 two frozen proxies.','At n=0 no adaptive rule: regional and donor mean only. No padding. No extra target labels.','Retrospective plaintext local evaluation of the existing personalization rule; not a new isolated SMPC experiment. Conditional temporal bootstrap with common calendar draws, no independent-seed inference.'])

def tune(st,dataset,info,config,core,cache):
    i=info['fold']; inner=folds(dataset)[i][0]; donors=info['donors']; proxies=info['proxies']; caps=w.CAPS if dataset=='weight' else v.CAPS
    if info['target'] in donors or not set(proxies)<=set(donors): raise ValueError('Invalid donor roster')
    scores=np.zeros(len(GRID)); counts=[]; alpha=config['alpha']
    for cap in caps:
        if cap==0: continue
        ps=info['proxies_by_cap'][str(cap)] if dataset=='weight' else [p for p in proxies if st.n[(inner,p)]>=cap]
        if len(ps)<2: continue
        for p in ps:
            dd=tuple(n for n in donors if n!=p); k=(inner,dd,tuple(sorted(config.items())))
            if k not in cache: cache[k]=v.fit_global(st,inner,dd,0,config,core)
            g=cache[k]; rows=st.prefix[(inner,p)][:cap]
            if len(rows)!=cap: raise ValueError('Proxy cap unavailable')
            Z,y,(d,_,_)=design(rows,g,alpha); m=st.eval[(i,'val',p)]
            for j,(lm,n0) in enumerate(GRID):
                t=prox(Z,y,g[0],alpha,lam_rule(cap,d,lm,n0)); scores[j]+=v.err(t,g[1],m)
            counts.append(dict(proxy=p,cap=cap))
    if not counts: raise ValueError('No eligible tuning pairs')
    mean=scores/len(counts); idx=int(np.argmin(mean)); lm,n0=GRID[idx]
    return dict(lmax=lm,n0=n0,alpha=alpha,validation_pairs=counts,grid_scores=[dict(lmax=a,n0=b,mean_rmse=float(s)) for (a,b),s in zip(GRID,mean)])

def evaluate(st,dataset,c,core,cache):
    info=c['info']; config=c['tuning']['config']; i=info['fold']; target=info['target']; outer=folds(dataset)[i][1]; m=st.eval[(i,'test',target)]
    selected=tune(st,dataset,info,config,core,cache); results=[]; max_delta=0.
    for seed in v.SEEDS:
        g=v.fit_global(st,outer,info['donors'],seed,config,core)
        for r in (x for x in c['records'] if x['seed']==seed):
            cap=r['cap']; rows=st.prefix[(outer,target)][:cap]
            if len(rows)!=cap: raise ValueError('Reference cap unavailable')
            cc=w.candidates(rows,g,cap,core,seed,config) if dataset=='weight' else v.candidates(rows,g,cap,core,seed,config,False)
            rmse={}; daily={}
            for method in METHODS[:-1]:
                if method not in r['selection']: continue
                val,days=v.err(*cc[r['selection'][method]],m,True); delta=abs(val-r['rmse'][method]); max_delta=max(max_delta,delta)
                if delta>TOL: raise ValueError(f'Baseline replay mismatch {key(r)} {method} {delta}')
                rmse[method]=val; daily[method]=days
            diag=None
            if cap>0:
                Z,y,(d,reg,loo)=design(rows,g,selected['alpha']); lam=lam_rule(cap,d,selected['lmax'],selected['n0']); t=prox(Z,y,g[0],selected['alpha'],lam)
                rmse['adaptive_rule'],daily['adaptive_rule']=v.err(t,g[1],m,True)
                diag=dict(d=d,regional_mse=reg,local_loo_mse=loo,lambda_adaptive=lam,lmax=selected['lmax'],n0=selected['n0'])
            results.append(dict(fold=i,target=target,seed=seed,cap=cap,test_rows=r['test_rows'],rmse=rmse,daily=daily,adaptive=diag))
    return dict(info=info,config=config,tuning=selected,records=results,max_baseline_replay_delta=max_delta)

def summarize(records):
    out=[]
    for fold in (0,1,'all'):
        for cap in sorted({r['cap'] for r in records}):
            rs=[r for r in records if r['cap']==cap and (fold=='all' or r['fold']==fold)]
            if not rs: continue
            row=dict(fold=fold,cap=cap,site_seed_pairs=len(rs),site_fold_pairs=len({(r['fold'],r['target']) for r in rs}))
            for meth in METHODS:
                a=[r['rmse'][meth] for r in rs if meth in r['rmse']]; row[meth+'_rmse']=float(np.mean(a)) if len(a)==len(rs) else None
            for b in METHODS[:-1]:
                a=[(r['rmse']['adaptive_rule'],r['rmse'][b]) for r in rs if 'adaptive_rule' in r['rmse'] and b in r['rmse']]
                row['adaptive_vs_'+b+'_wins']=int(sum(x<y for x,y in a)) if len(a)==len(rs) else None
                row['adaptive_vs_'+b+'_gain_pct']=float(100*(1-np.mean([x for x,y in a])/np.mean([y for x,y in a]))) if len(a)==len(rs) and np.mean([y for x,y in a])>0 else None
            out.append(row)
    return out

def bootstrap(records,draws=500,block=7):
    out=[]
    for i in (0,1):
        for cap in sorted({r['cap'] for r in records if r['cap']>0}):
            rs=[r for r in records if r['fold']==i and r['cap']==cap]
            if not rs: continue
            days=sorted({d for r in rs for d in r['daily']['adaptive_rule']}); cal=pd.date_range(days[0],days[-1],freq='D').strftime('%Y-%m-%d').tolist(); D=len(cal)
            if D<2*block: continue
            rng=v.rng('bootstrap',i,cap); ix=[np.concatenate([np.arange(s,s+block) for s in rng.integers(0,D-block+1,size=math.ceil(D/block))])[:D] for _ in range(draws)]
            weights=np.array([np.bincount(a,minlength=D) for a in ix]); den=weights@np.array([[r['daily']['adaptive_rule'].get(d,[0,0])[1] for d in cal] for r in rs]).T; valid=(den>0).all(1)
            for base in ('local_ridge','local_ridge_shared','fed_global','prox_fixed','fed_sgd'):
                if not all(base in r['daily'] for r in rs): continue
                point=float(np.mean([r['rmse'][base]-r['rmse']['adaptive_rule'] for r in rs])); q=[None,None]
                if valid.any():
                    def boot(m):
                        e=np.array([[r['daily'][m].get(d,[0,0])[0] for d in cal] for r in rs]); return np.sqrt((weights[valid]@e.T)/den[valid]).mean(1)
                    q=np.quantile(boot(base)-boot('adaptive_rule'),[.025,.975]).tolist()
                out.append(dict(fold=i,cap=cap,method='adaptive_rule',baseline=base,mean_gain=point,low=q[0],high=q[1],valid_draws=int(valid.sum()),requested=draws,block_days=block))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--dataset',choices=['weight','bdg2'],required=True); ap.add_argument('--phase',choices=['freeze','test'],required=True); ap.add_argument('--reference-dir',type=Path,required=True); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--accept-retrospective-test',action='store_true'); a=ap.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v13_adaptive_plan.json'; p=freeze(a.dataset,a.reference_dir)
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        v.atomic(pp,p); print('FROZEN',pp,'SHA256:',v.sha(pp),'scenarios:',p['scenario_count'],'positive:',p['positive_scenarios']); return
    if not a.dataset_dir or not a.plan_sha256 or v.sha(pp)!=a.plan_sha256 or v.read(pp)!=p: raise ValueError('Frozen plan mismatch')
    if not a.accept_retrospective_test: ap.error('requires --accept-retrospective-test')
    ref=read_reference(a.dataset,a.reference_dir)
    if a.dataset=='weight':
        st,audit=w.load_weight(a.dataset_dir)
        if canon(audit)!=v.read(a.reference_dir/'weight_audit.json'): raise ValueError('Weight audit mismatch')
        cov=w.coverage(st,ref['plan']['sites'])
    else:
        st=v.load_bdg(a.dataset_dir); cov=v.coverage(st,'bdg2',ref['plan']['sites'])
    if cov!=ref['coverage']: raise ValueError('Coverage mismatch')
    core=v.original_core(); cache={}; ck=out/'checkpoints'; ck.mkdir(exist_ok=True); records=[]; deltas=[]
    for j,((i,target),c) in enumerate(ref['checkpoints'].items()):
        cp=ck/f'fold{i}_{target}.json'
        if cp.exists():
            r=v.read(cp)
            if r['plan_sha256']!=v.sha(pp) or r['info']!=c['info'] or r['config']!=c['tuning']['config'] or {key(x) for x in r['records']}!={key(x) for x in c['records']}: raise ValueError('Stale checkpoint')
        else:
            r=evaluate(st,a.dataset,c,core,cache); r['plan_sha256']=v.sha(pp); v.atomic(cp,r)
        records+=r['records']; deltas.append(r['max_baseline_replay_delta']); print(f'{j+1}/{len(ref["checkpoints"])} fold {i} {target}: {len(r["records"])} scenarios; replay delta={deltas[-1]:.3g}',flush=True)
    if len(records)!=p['scenario_count'] or len({key(r) for r in records})!=len(records) or sum('adaptive_rule' in r['rmse'] for r in records)!=p['positive_scenarios']: raise ValueError('Scenario count mismatch')
    summary=summarize(records); ci=bootstrap(records); v.write_csv(out/'v13_adaptive_summary.csv',summary); v.write_csv(out/'v13_adaptive_bootstrap.csv',ci)
    v.atomic(out/'v13_adaptive_results.json',dict(plan_sha256=v.sha(pp),dataset=a.dataset,records=[{k:x for k,x in r.items() if k!='daily'} for r in records],summary=summary,bootstrap=ci,max_baseline_replay_delta=max(deltas))); print('SAVED',out,'scenarios',len(records),'adaptive',p['positive_scenarios'],'max replay delta',max(deltas),flush=True)
if __name__=='__main__': main()
