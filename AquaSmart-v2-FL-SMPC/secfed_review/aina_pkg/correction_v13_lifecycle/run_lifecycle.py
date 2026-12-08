"""Retrospective BDG2 lifecycle, original five policies; plaintext, cost projection only."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
import argparse, sys, math
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'correction_v12c'))
import run_v12c as v
SOURCE=HERE/'v6_bdg2_manifest.json'
POLICIES=('stale','local_m','fed_q','fed_m','fed_q+local_m')
SEEDS=tuple(range(5)); WINDOWS=('rolling3','expanding'); PER=250; D=7
BYTES_ROUND=236600  # historical dropout-capable estimate from original lifecycle, NOT fixed-roster measurement
WEATHER=['airTemperature','dewTemperature','windSpeed']

def month_start(m): return pd.Timestamp('2016-01-01')+pd.DateOffset(months=m)
def cutoff(m): return month_start(m)-pd.Timedelta(days=2)
def configs():
    return [{k:r[k] for k in ('seed','global_config','sgd_config')} for r in v.read(SOURCE)['runs']]
def plan():
    a=v.read(SOURCE); names=a['audit']['eligible_for_training']; conf=configs()
    if len(names)!=15 or [x['seed'] for x in conf]!=list(SEEDS): raise ValueError('Original cohort/config mismatch')
    files=[Path(__file__),SOURCE,HERE/'original_twin_lifecycle.py',ROOT/'correction_v12c'/'run_v12c.py',ROOT/'SecFed_Digital_Twin_code'/'sims'/'rcore.py']
    return dict(protocol='secfed-v13-lifecycle-bdg2-1',sites=names,seeds=list(SEEDS),windows=list(WINDOWS),policies=list(POLICIES),configs=conf,cap_per_site_month=PER,embargo_days=2,initial_cutoff=str(cutoff(12)),evaluation_months=[str(month_start(m).date()) for m in range(12,24)],historical_bytes_per_round=BYTES_ROUND,hashes={p.relative_to(ROOT).as_posix():v.sha(p) for p in files},rules=['Historical V6 configurations; retrospective, not untouched holdout.','Initial fit uses 2016 strictly before January 2017 minus two days.','At each refresh, last month sampled only after applying two-day embargo. Previous months fully eligible. No test-month data used for fitting.','Rolling3 uses previous three months; expanding uses all past months since January 2016. Fixed scaler from initial fit.','Original policies reset regional model from zero on refresh and personalize from current regional anchor (not incremental warm-start).','Evaluate exact full-month moments, no sampling. Missing site/month raises error.','Communication incremental over common initial deployment, historical 236600 bytes/round projection, not actual network or fixed-roster measurement. Local compute not costed by traffic.','Primary endpoints site-month macro RMSE and pooled micro RMSE; seed replicates not independent sites.'])

def collect(directory,names):
    audit=v.read(SOURCE)['audit']
    for n,info in audit['data'].items():
        p=directory/(n+'.csv')
        if p.stat().st_size!=info['bytes'] or v.sha(p)!=info['sha256']: raise ValueError('BDG2 fingerprint mismatch '+n)
    md=pd.read_csv(directory/'metadata.csv'); md.sqm=pd.to_numeric(md.sqm,errors='coerce'); headers=pd.read_csv(directory/'electricity.csv',nrows=0).columns
    md=md[md.site_id.astype(str).isin(names)&np.isfinite(md.sqm)&(md.sqm>0)&md.building_id.isin(headers)]
    groups={n:md[md.site_id.astype(str)==n] for n in names}
    wx=pd.read_csv(directory/'weather.csv',usecols=['timestamp','site_id']+WEATHER); wx.timestamp=pd.to_datetime(wx.timestamp,errors='raise')
    for c in WEATHER: wx[c]=pd.to_numeric(wx[c],errors='coerce')
    wx=wx.set_index(['site_id','timestamp'])[WEATHER]
    if not wx.index.is_unique: raise ValueError('Duplicate weather timestamp')
    res={}; mom={}; counts={}; prev=None
    for ci,chunk in enumerate(pd.read_csv(directory/'electricity.csv',usecols=['timestamp']+list(md.building_id),chunksize=168)):
        t=pd.to_datetime(chunk.timestamp,errors='raise')
        if t.isna().any() or t.dt.tz is not None or not t.is_monotonic_increasing or t.duplicated().any() or (prev is not None and t.iloc[0]<=prev): raise ValueError('Invalid timestamps')
        prev=t.iloc[-1]; h=t.dt.hour.to_numpy(); sn=np.sin(2*np.pi*h/24); cs=np.cos(2*np.pi*h/24); we=(t.dt.dayofweek.to_numpy()>=5).astype(float); mon=((t.dt.year-2016)*12+t.dt.month-1).to_numpy()
        for n,g in groups.items():
            vals=chunk[list(g.building_id)].apply(pd.to_numeric,errors='coerce').to_numpy(float)
            w=wx.reindex(pd.MultiIndex.from_arrays([[n]*len(t),t],names=['site_id','timestamp'])).to_numpy(float)
            good=np.isfinite(vals)&(vals>0)&np.isfinite(w).all(1)[:,None]; ii,jj=np.nonzero(good)
            rows=np.column_stack((w[ii],sn[ii],cs[ii],we[ii],np.log(g.sqm.to_numpy(float))[jj],np.log1p(vals[ii,jj]))); times=t.to_numpy()[ii]; months=mon[ii]
            for m0 in np.unique(months):
                m=int(m0)
                if not 0<=m<24: continue
                sel=months==m; a=rows[sel]; ts=times[sel]; b=a[ts<np.datetime64(cutoff(m+1))]
                counts[(n,m,'full')]=counts.get((n,m,'full'),0)+len(a); counts[(n,m,'embargo')]=counts.get((n,m,'embargo'),0)+len(b)
                if m>=12:
                    z=np.c_[a[:,:-1],np.ones(len(a)),a[:,-1]]; mom[(n,m)]=mom.get((n,m),0)+z.T@z
                if m<23:
                    for s in SEEDS:
                        for tag,part in [('full',a),('embargo',b)]:
                            key=(s,n,m,tag)
                            if key not in res: res[key]=v.Reservoir(f'lifecycle|{s}|{n}|{m}|{tag}',PER)
                            res[key].add(part)
        if ci%20==0: print('BDG2 read through',prev,flush=True)
    for n in names:
        def total(start,end): return sum(counts.get((n,m,'embargo' if m==end-1 and end!=24 else 'full'),0) for m in range(start,end))
        expected=audit['sites'][n]['partitions']
        for part,lo,hi in [('fit',0,12),('validation',12,18),('test',18,24)]:
            if total(lo,hi)!=expected[part]['valid_rows']: raise ValueError('Original audit mismatch '+n+' '+part)
        for m in range(12,24):
            if counts.get((n,m,'full'),0)<=0: raise ValueError('Empty evaluation month '+n+str(m))
    return {k:r.result(D) for k,r in res.items()},mom,counts

def window(buf,names,seed,m,kind):
    start=0 if kind=='expanding' else max(0,m-3)
    out={}
    for n in names:
        parts=[buf.get((seed,n,j,'embargo' if j==m-1 else 'full'),np.empty((0,D+1))) for j in range(start,m)]
        out[n]=np.vstack(parts)
        if not len(out[n]): raise ValueError('No eligible history '+n+' month '+str(m))
    return out

def run_seed(buf,mom,names,rec,kind,core,months=range(12,24)):
    seed=rec['seed']; gc=rec['global_config']; pc=rec['sgd_config']; core.P=D+1
    initial=window(buf,names,seed,12,'expanding'); sc=v.scaler(np.vstack(list(initial.values()))[:,:-1])
    def S(raw): return {n:(v.xy(raw[n],sc),)*2 for n in names}
    def adapt(w,raw):
        site=S(raw)
        return {n:core.local_train(*site[n][0],w,pc['alpha'],np.random.default_rng(np.random.SeedSequence([seed,i,913])),epochs=pc['epochs'],lr=pc['lr']) for i,n in enumerate(names)}
    def fit(raw):
        w=core.fedavg(S(raw),names,gc['alpha'],seed,T=gc['rounds'],lr=gc['lr'],epochs=gc['epochs'],mode='plain')['w']; return w,adapt(w,raw)
    w0,st0=fit(initial); state={p:(w0,st0) for p in POLICIES}; rounds={p:0 for p in POLICIES}; local_updates={p:0 for p in POLICIES}; last_reg={p:0 for p in POLICIES}; last_local={p:0 for p in POLICIES}; rows=[]; schedule=[]
    for m in months:
        raw=window(buf,names,seed,m,kind); quarter=(m-12)%3==0
        wm,sm=fit(raw)
        state['fed_m']=(wm,sm); rounds['fed_m']+=gc['rounds']; local_updates['fed_m']+=1; last_reg['fed_m']=last_local['fed_m']=m-11
        if quarter:
            for p in ('fed_q','fed_q+local_m'):
                state[p]=(wm,sm); rounds[p]+=gc['rounds']; local_updates[p]+=1; last_reg[p]=last_local[p]=m-11
        else:
            p='fed_q+local_m'; wr=state[p][0]; state[p]=(wr,adapt(wr,raw)); local_updates[p]+=1; last_local[p]=m-11
        state['local_m']=(w0,adapt(w0,raw)); local_updates['local_m']+=1; last_local['local_m']=m-11
        for p,(wr,site) in state.items():
            for n in names:
                M=mom[(n,m)]; count=int(round(M[-2,-2])); s=v.err(site[n],sc,{'month':M}); r=v.err(wr,sc,{'month':M})
                rows.append(dict(window=kind,seed=seed,month=m-11,policy=p,site=n,site_twin=s,regional=r,test_rows=count,site_sse=s*s*count,regional_sse=r*r*count,cum_rounds=rounds[p],cum_MB=rounds[p]*BYTES_ROUND/1e6,local_updates=local_updates[p],last_reg_month=last_reg[p],last_local_month=last_local[p]))
        schedule.append(dict(month=m-11,cutoff=str(cutoff(m)),train_rows={n:len(a) for n,a in raw.items()},quarter=quarter))
    return dict(rows=rows,schedule=schedule,initial_train_rows={n:len(a) for n,a in initial.items()},initial_rounds=gc['rounds'])

def summarize(rows):
    out=[]
    for kind in WINDOWS:
        for p in POLICIES:
            for month in ['all']+list(range(1,13)):
                rr=[r for r in rows if r['window']==kind and r['policy']==p and (month=='all' or r['month']==month)]
                if not rr: continue
                end=max(r['month'] for r in rr); last=[r for r in rr if r['month']==end]; N=sum(r['test_rows'] for r in rr)
                out.append(dict(window=kind,policy=p,month=month,comparisons=len(rr),site_macro=float(np.mean([r['site_twin'] for r in rr])),site_micro=math.sqrt(sum(r['site_sse'] for r in rr)/N),regional_macro=float(np.mean([r['regional'] for r in rr])),regional_micro=math.sqrt(sum(r['regional_sse'] for r in rr)/N),mean_cum_rounds=float(np.mean([r['cum_rounds'] for r in last])),mean_cum_MB=float(np.mean([r['cum_MB'] for r in last])),local_updates=last[0]['local_updates']))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--phase',choices=['freeze','test'],required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--plan-sha256'); ap.add_argument('--accept-retrospective-test',action='store_true'); a=ap.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v13_lifecycle_plan.json'; current=plan()
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        v.atomic(pp,current); print('FROZEN',pp,'SHA256:',v.sha(pp)); return
    if not a.dataset_dir or not a.accept_retrospective_test or not a.plan_sha256 or v.sha(pp)!=a.plan_sha256 or v.read(pp)!=current: raise ValueError('Frozen protocol mismatch or missing retrospective acknowledgement')
    names=current['sites']; buf,mom,counts=collect(a.dataset_dir,names); v.atomic(out/'audit.json',dict(original_fingerprints_verified=True,original_partition_counts_verified=True,counts=[dict(site=n,month=m,kind=k,rows=c) for (n,m,k),c in sorted(counts.items())])); core=v.original_core(); ck=out/'checkpoints'; ck.mkdir(exist_ok=True); rows=[]
    for kind in WINDOWS:
        for rec in current['configs']:
            s=rec['seed']; cp=ck/f'{kind}_{s}.json'
            if cp.exists():
                obj=v.read(cp)
                if obj['plan_sha256']!=v.sha(pp): raise ValueError('Stale checkpoint')
            else:
                obj=run_seed(buf,mom,names,rec,kind,core); obj['plan_sha256']=v.sha(pp); v.atomic(cp,obj)
            rows+=obj['rows']; print(kind,'seed',s,'scenarios',len(obj['rows']),flush=True)
    keys={(r['window'],r['seed'],r['month'],r['policy'],r['site']) for r in rows}
    if len(rows)!=9000 or len(keys)!=9000: raise ValueError('Incomplete or duplicate coverage')
    summary=summarize(rows); v.write_csv(out/'v13_lifecycle_summary.csv',summary); v.write_csv(out/'v13_lifecycle_records.csv',rows); v.atomic(out/'v13_lifecycle_results.json',dict(plan_sha256=v.sha(pp),records=rows,summary=summary)); print('SAVED',out,'scenarios',len(rows),flush=True)
if __name__=='__main__': main()
