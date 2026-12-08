"""V12C: retrospective rolling-origin, donor-only tuning, cold-start transfer.
Run from aina_pkg. No cryptographic execution. No test-based model selection.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import argparse, csv, hashlib, json, math, sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
TWIN=ROOT/'SecFed_Digital_Twin_code'
CAPS=(0,5,10,25,50,100)
SEEDS=tuple(range(5))
ALPHAS=(.001,.01,.1,1.,10.,100.)
GLOBALS=tuple(dict(alpha=a,lr=l,epochs=1,rounds=t) for a,l,t in product((.001,.1),(.01,.05),(20,40)))
SGDS=tuple((lr,e) for lr,e in product((.005,.01,.05),(1,5,10)))
LAMBDAS=(.01,.1,1.,10.,100.)
CS=(.1,1.,10.,100.,1000.)
METHODS=('donor_mean','fed_global','local_mean','local_ridge','local_ridge_shared','fed_sgd','prox_fixed','prox_n','prox_compat','selected','persistence','local_snapshot')
TUNABLE=('fed_global','local_mean','local_ridge','local_ridge_shared','fed_sgd','prox_fixed','prox_n','prox_compat','persistence','local_snapshot','donor_mean')
FOLDS={'bdg2':[('2016-07-01','2017-01-01','2017-07-01'),('2017-01-01','2017-07-01','2018-01-01')],
       'do':[('2021-07-10','2021-07-20','2021-08-10'),('2021-07-20','2021-08-10',None)]}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def atomic(p,obj):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(p)
def rng(*args):
    return np.random.default_rng(int.from_bytes(hashlib.sha256('|'.join(map(str,args)).encode()).digest()[:8],'little'))
def sources(dataset):
    if dataset=='do': return TWIN/'correction_v11'/'pond_twin_plan.json'
    return ROOT/'correction_v10'/'references'/'v6_bdg2_manifest.json'
def original_core():
    sys.path.insert(0,str(TWIN/'sims'))
    import rcore
    return rcore

def plan(dataset):
    source=sources(dataset); p=read(source)
    files=[Path(__file__),source,TWIN/'sims'/'rcore.py']
    if dataset=='do':
        files += [TWIN/'correction_v11'/n for n in ('pond_twin.py','learning.py','settings.py')]
        files += [TWIN/'correction_v1'/'protocol.py',TWIN/'correction_v5'/'run_synchronized.py',TWIN/'correction_v4'/'run_frozen.py',TWIN/'correction_v3'/'run_adaptive.py',TWIN/'correction_v2'/'run_personalized.py',TWIN/'correction_v1'/'run_corrected.py']
    names=sorted(p['sites'] if dataset=='do' else p['audit']['eligible_for_training'])
    if len(names)!=(8 if dataset=='do' else 15): raise ValueError('Unexpected original cohort')
    return dict(protocol='secfed-v12c-rolling-donor-tuning-1',dataset=dataset,sites=names,folds=FOLDS[dataset],caps=CAPS,seeds=SEEDS,
        global_grid=GLOBALS,alphas=ALPHAS,sgd_grid=SGDS,lambdas=LAMBDAS,c_grid=CS,methods=METHODS,
        hashes={f.relative_to(ROOT).as_posix():sha(f) for f in files},
        rules=['Exploratory retrospective; both outer calendars may have been seen in earlier work.',
               'Each outer target is excluded from all donor tuning, training and normalization.',
               'Two deterministic eligible pseudo-target donors, chosen by stable hash order; inner models exclude both outer target and pseudo-target.',
               'Tune on inner later-period pseudo-target RMSE only; tune seed 0, refit all 5 seeds on outer training.',
               'Target calibration first n chronological labeled rows/windows from outer training; no extra labels for local validation. BDG2 simultaneous building-hours ordered by metadata.',
               'Donor training uses up to 3000 BDG2 rows per seed/stage; all DO windows. Each fold requires donor training >=100 rows and pseudo-target inner evaluation >=20 rows. Target cap can be unavailable; no substitution.',
               'Outer target eligible if >=5 outer train and >=20 outer test rows. At least three mature donors with >=100 rows at both inner and outer stages; two eligible pseudo-targets required. Coverage reported.',
               'Primary endpoint mean target RMSE over matched site-seed pairs per fold/cap. Compare tuned baselines, never pick best using outer test.',
               'Fixed proximal lambda and adaptive c selected across positive caps, weighting each available cap equally. Other local hyperparameters selected per cap. Selector uses pseudo-target validation by cap, not outer target labels.',
               'Compatibility multiplier clip(donor train RMSE / target calibration RMSE,0.25,4); lambda=c/(n+1)*multiplier. No novelty or performance guarantee.',
               'DO states split before replay, preserving original preprocessing; BDG2 2-day embargo before each cutoff, same feature schema and valid rows.',
               'Plaintext only. Daily SSE retained for conditional temporal block bootstrap; no independent-seed inference. DO sensitivity uses forecast origins at wall-clock hours divisible by 4, so no raw hours overlap within each site.'])

def scaler(x):
    mu=x.mean(0); sd=x.std(0); return mu,np.where(sd<1e-8,1.,sd)
def xy(rows,sc): return (rows[:,:-1]-sc[0])/sc[1],rows[:,-1]
def ridge(x,y,a,anchor=None,lam=0.):
    z=np.c_[x,np.ones(len(y))]; d=z.shape[1]; reg=np.eye(d)*a; reg[-1,-1]=0
    return np.linalg.solve(z.T@z/len(y)+reg+lam*np.eye(d),z.T@y/len(y)+(0 if anchor is None else lam*anchor))
def raw_vector(w,sc):
    slopes=w[:-1]/sc[1]; return np.r_[slopes,w[-1]-sc[0]@slopes,-1.]
def moments(rows,days):
    z=np.c_[rows[:,:-1],np.ones(len(rows)),rows[:,-1]]
    out={}
    for day in np.unique(days):
        a=z[days==day]; out[str(day)]=a.T@a
    return out

def count(m): return int(round(sum(v[-2,-2] for v in m.values())))
def err(w,sc,m,details=False):
    v=raw_vector(w,sc); days={}
    if not details:
        A=np.sum(list(m.values()),axis=0); e=float(v@A@v); tol=1e-9*max(1.,float(np.abs(v)@np.abs(A)@np.abs(v)))
        if e < -tol: raise ValueError('negative SSE')
        return math.sqrt(max(0.,e)/A[-2,-2])
    for day,A in m.items():
        e=float(v@A@v); tol=1e-9*max(1.,float(np.abs(v)@np.abs(A)@np.abs(v)))
        if e < -tol: raise ValueError('negative SSE')
        days[day]=[max(0.,e),int(round(A[-2,-2]))]
    n=sum(a[1] for a in days.values()); score=math.sqrt(sum(a[0] for a in days.values())/n)
    return (score,days) if details else score

class Store:
    def __init__(self): self.train={}; self.prefix={}; self.eval={}; self.n={}; self.nonoverlap={}
    def add_train(self,key,rows):
        self.n[key]=len(rows); self.prefix[key]=rows[:100].copy()
        for s in SEEDS: self.train[key+(s,)]=rows
    def add_eval(self,key,rows,days): self.eval[key]=moments(rows,days)


def load_do(directory):
    sys.path.insert(0,str(TWIN/'correction_v11')); import pond_twin as twin
    source=read(sources('do')); st=Store(); cuts=sorted({v for fold in FOLDS['do'] for v in fold[:2]})
    for n,info in sorted(source['sites'].items()):
        h=twin.hourly_readings(directory/f'{n}.csv',info)
        def make(start,end):
            h2=h
            if start: h2=h2.loc[h2.index>pd.Timestamp(start)]
            if end: h2=h2.loc[h2.index<pd.Timestamp(end)]
            x,y,t=twin.replay(h2); return np.c_[x,y],t
        for cut in cuts: st.add_train((cut,n),make(None,cut)[0])
        for i,(inner,outer,end) in enumerate(FOLDS['do']):
            for label,a,b in [('val',inner,outer),('test',outer,end)]:
                rows,t=make(a,b); days=t.normalize().strftime('%Y-%m-%d').to_numpy(); st.add_eval((i,label,n),rows,days)
                if label=='test':
                    ix=(t.hour % 4)==0; st.nonoverlap[(i,n)]=moments(rows[ix],days[ix])
        if st.n[(source['cut2'][:10],n)]!=info['train'] or count(st.eval[(1,'test',n)])!=info['test']: raise ValueError('Original DO count mismatch '+n)
    return st

class Reservoir:
    """Uniform random priority sample in a single pass, bounded memory."""
    def __init__(self,seed,cap=3000): self.r=rng('reservoir',seed); self.cap=cap; self.keys=np.empty(0); self.rows=None
    def add(self,rows):
        if not len(rows): return
        k=self.r.random(len(rows)); a=rows
        if self.rows is not None: k=np.r_[self.keys,k]; a=np.vstack([self.rows,rows])
        j=np.argpartition(k,self.cap-1)[:self.cap] if len(k)>self.cap else np.arange(len(k)); self.keys=k[j]; self.rows=a[j]
    def result(self,d): return self.rows[np.argsort(self.keys)] if self.rows is not None else np.empty((0,d+1))

def load_bdg(directory):
    original=read(sources('bdg2')); audit=original['audit']; names=sorted(audit['eligible_for_training']); st=Store()
    for n,info in audit['data'].items():
        p=directory/(n+'.csv')
        if p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']: raise ValueError('BDG2 fingerprint mismatch '+n)
    weather=['airTemperature','dewTemperature','windSpeed']; cuts=sorted({v for f in FOLDS['bdg2'] for v in f[:2]}); gap=pd.Timedelta(days=2)
    md=pd.read_csv(directory/'metadata.csv'); md.sqm=pd.to_numeric(md.sqm,errors='coerce'); headers=pd.read_csv(directory/'electricity.csv',nrows=0).columns
    md=md[md.site_id.astype(str).isin(names)&np.isfinite(md.sqm)&(md.sqm>0)&md.building_id.isin(headers)]
    groups={n:md[md.site_id.astype(str)==n] for n in names}
    wx=pd.read_csv(directory/'weather.csv',usecols=['timestamp','site_id']+weather); wx.timestamp=pd.to_datetime(wx.timestamp,errors='raise')
    for c in weather: wx[c]=pd.to_numeric(wx[c],errors='coerce')
    wx=wx.set_index(['site_id','timestamp'])[weather]
    if not wx.index.is_unique: raise ValueError('Duplicate weather timestamp')
    res={(cut,n,s):Reservoir(f'{cut}|{n}|{s}') for cut in cuts for n in names for s in SEEDS}
    for cut in cuts:
        for n in names: st.n[(cut,n)]=0; st.prefix[(cut,n)]=np.empty((0,8))
    for i in range(2):
        for label in ('val','test'):
            for n in names: st.eval[(i,label,n)]={}
    prev=None
    for chunk_no,chunk in enumerate(pd.read_csv(directory/'electricity.csv',usecols=['timestamp']+list(md.building_id),chunksize=168)):
        t=pd.to_datetime(chunk.timestamp,errors='raise')
        if t.isna().any() or t.dt.tz is not None or not t.is_monotonic_increasing or t.duplicated().any() or (prev is not None and t.iloc[0]<=prev): raise ValueError('Invalid BDG2 timestamps')
        prev=t.iloc[-1]; h=t.dt.hour.to_numpy(); sn=np.sin(2*np.pi*h/24); cs=np.cos(2*np.pi*h/24); we=(t.dt.dayofweek.to_numpy()>=5).astype(float); days=t.dt.strftime('%Y-%m-%d').to_numpy()
        for n,g in groups.items():
            v=chunk[list(g.building_id)].apply(pd.to_numeric,errors='coerce').to_numpy(float)
            w=wx.reindex(pd.MultiIndex.from_arrays([[n]*len(t),t],names=['site_id','timestamp'])).to_numpy(float)
            good=np.isfinite(v)&(v>0)&np.isfinite(w).all(1)[:,None]; area=np.log(g.sqm.to_numpy(float)); ii,jj=np.nonzero(good)
            rows=np.column_stack((w[ii],sn[ii],cs[ii],we[ii],area[jj],np.log1p(v[ii,jj]))); times=t.to_numpy()[ii]
            for cut in cuts:
                part=rows[(times>=np.datetime64('2016-01-01'))&(times<np.datetime64(pd.Timestamp(cut)-gap))]; key=(cut,n); st.n[key]+=len(part)
                need=100-len(st.prefix[key]);
                if need>0: st.prefix[key]=np.vstack([st.prefix[key],part[:need]])
                for s in SEEDS: res[key+(s,)].add(part)
            for i,(inner,outer,end) in enumerate(FOLDS['bdg2']):
                for label,a,b in [('val',inner,outer),('test',outer,end)]:
                    endtime=pd.Timestamp(b) if b=='2018-01-01' else pd.Timestamp(b)-gap
                    mask=(times>=np.datetime64(a))&(times<np.datetime64(endtime)); mm=moments(rows[mask],days[ii][mask]); dst=st.eval[(i,label,n)]
                    for day,A in mm.items(): dst[day]=dst.get(day,0)+A
        if chunk_no%20==0: print('BDG2 read through',prev,flush=True)
    for key,v in res.items(): st.train[key]=v.result(7)
    for n in names:
        if count(st.eval[(1,'test',n)])!=audit['sites'][n]['partitions']['test']['valid_rows']: raise ValueError('Original BDG2 test count mismatch '+n)
    return st


def fit_global(st,cut,donors,seed,config,core):
    rows=[st.train[(cut,n,seed)] for n in donors]; sc=scaler(np.vstack(rows)[:,:-1]); sites={n:(xy(a,sc),xy(a,sc)) for n,a in zip(donors,rows)}
    core.P=rows[0].shape[1]
    w=core.fedavg(sites,list(sites),config['alpha'],seed,T=config['rounds'],lr=config['lr'],epochs=config['epochs'],mode='plain')['w']
    y=np.concatenate([a[:,-1] for a in rows]); pred=np.concatenate([core.pred(w,sites[n][0][0]) for n in donors]); scale=float(np.sqrt(np.mean((pred-y)**2)))
    return w,sc,float(y.mean()),scale

def candidates(rows,g,cap,core,seed,config,do,params=None):
    w,sc,mean,donor_rmse=g; d=len(w)-1; zero=np.zeros(d+1)
    out={'fed_global':(w,sc),'donor_mean':(np.r_[np.zeros(d),mean],sc)}
    if do: out['persistence']=(zero,sc)
    if cap==0: return out
    x,y=xy(rows,sc); ls=scaler(rows[:,:-1]); xl,yl=xy(rows,ls); out['local_mean']=(np.r_[np.zeros(d),y.mean()],sc)
    discrepancy=float(np.sqrt(np.mean((core.pred(w,x)-y)**2))); mult=float(np.clip(donor_rmse/max(discrepancy,1e-8),.25,4.))
    for a in ALPHAS:
        out[f'local_ridge:{a}']=(ridge(xl,yl,a),ls); out[f'local_ridge_shared:{a}']=(ridge(x,y,a),sc)
        if do:
            # Expand snapshot slopes back into 6-dimensional model.
            cols=[0,3]; p=ridge(xl[:,cols],yl,a); full=zero.copy(); full[cols]=p[:-1]; full[-1]=p[-1]; out[f'local_snapshot:{a}']=(full,ls)
    for lr,ep in SGDS:
        out[f'fed_sgd:{lr}:{ep}']=(core.local_train(x,y,w,config['alpha'],rng('adapt',seed),epochs=ep,lr=lr),sc)
    for lam in LAMBDAS: out[f'prox_fixed:{lam}']=(ridge(x,y,config['alpha'],w,lam),sc)
    for c in CS:
        out[f'prox_n:{c}']=(ridge(x,y,config['alpha'],w,c/(cap+1)),sc)
        out[f'prox_compat:{c}']=(ridge(x,y,config['alpha'],w,c/(cap+1)*mult),sc)
    return out

def choose(scores): return min(scores,key=lambda k:(scores[k],k))
def tune(st,i,inner,target,donors,proxies,core,do,cache):
    # All candidate selection uses only proxy later-period validation.
    globals_by_proxy={}; scores={}
    for j,c in enumerate(GLOBALS):
        a=[]
        for p in proxies:
            dd=tuple(n for n in donors if n!=p); key=(inner,dd,j)
            if key not in cache: cache[key]=fit_global(st,inner,dd,0,c,core)
            g=cache[key]; a.append(err(g[0],g[1],{'all':np.sum(list(st.eval[(i,'val',p)].values()),axis=0)}))
        scores[j]=float(np.mean(a))
    j=choose(scores); config=GLOBALS[j]
    val={cap:{} for cap in CAPS}
    for p in proxies:
        g=cache[(inner,tuple(n for n in donors if n!=p),j)]; m={'all':np.sum(list(st.eval[(i,'val',p)].values()),axis=0)}
        for cap in CAPS:
            rows=st.prefix[(inner,p)][:cap]
            if len(rows)!=cap: continue
            for k,(w,sc) in candidates(rows,g,cap,core,0,config,do).items(): val[cap].setdefault(k,[]).append(err(w,sc,m))
    means={cap:{k:float(np.mean(v)) for k,v in kv.items() if len(v)==len(proxies)} for cap,kv in val.items()}
    # Common lambda/c across caps (mean relative RMSE to proxy global for equal cap weight).
    shared={}
    for fam,grid in [('prox_fixed',LAMBDAS),('prox_n',CS),('prox_compat',CS)]:
        choices={f'{fam}:{v}':float(np.mean([m[f'{fam}:{v}']/max(m['fed_global'],1e-12) for cap,m in means.items() if cap and f'{fam}:{v}' in m])) for v in grid}
        shared[fam]=choose(choices)
    selections={}
    for cap,m in means.items():
        sel={}
        for fam in TUNABLE:
            if fam in shared:
                if shared[fam] in m: sel[fam]=shared[fam]
            else:
                choices={k:v for k,v in m.items() if k==fam or k.startswith(fam+':')}
                if choices: sel[fam]=choose(choices)
        sel['selected']=sel[choose({f:m[k] for f,k in sel.items()})]; selections[cap]=sel
    return dict(config=config,global_val=scores,selections=selections,validation_means=means,proxies=proxies)

def coverage(st,dataset,names):
    out=[]
    for i,(inner,outer,end) in enumerate(FOLDS[dataset]):
        mature=[n for n in names if st.n[(inner,n)]>=100 and st.n[(outer,n)]>=100]
        for n in names:
            donors=[p for p in mature if p!=n]; eligible=[p for p in donors if count(st.eval[(i,'val',p)])>=20]
            # deterministic rotation; two pseudo-targets only (bounded tuning cost)
            eligible=sorted(eligible,key=lambda p:hashlib.sha256(f'{i}|{n}|{p}'.encode()).hexdigest()); proxies=eligible[:2]
            nt=count(st.eval[(i,'test',n)]); train=st.n[(outer,n)]
            ok=len(donors)>=3 and len(proxies)==2 and train>=5 and nt>=20
            out.append(dict(fold=i,target=n,donors=donors,proxies=proxies,inner_train=st.n[(inner,n)],outer_train=train,test_rows=nt,eligible=ok))
    return out

def evaluate_target(st,dataset,info,core,cache):
    i=info['fold']; target=info['target']; inner,outer,_=FOLDS[dataset][i]; donors=info['donors']; do=dataset=='do'
    tuning=tune(st,i,inner,target,donors,info['proxies'],core,do,cache); config=tuning['config']; records=[]; m=st.eval[(i,'test',target)]
    for seed in SEEDS:
        g=fit_global(st,outer,donors,seed,config,core)
        for cap in CAPS:
            rows=st.prefix[(outer,target)][:cap]
            if len(rows)!=cap: continue
            cc=candidates(rows,g,cap,core,seed,config,do); selection=tuning['selections'][cap]; scores={}; daily={}; nonoverlap={}
            sparse=st.nonoverlap.get((i,target),{})
            for fam,k in selection.items():
                w,sc=cc[k]; scores[fam],daily[fam]=err(w,sc,m,True)
                if sparse: nonoverlap[fam]=err(w,sc,sparse)
            # Fixed V12A/B-style settings not claimed here: fed_sgd is validation tuned.
            records.append(dict(fold=i,target=target,seed=seed,cap=cap,test_rows=info['test_rows'],rmse=scores,daily=daily,selection=selection,nonoverlap_rmse=nonoverlap,nonoverlap_count=count(sparse)))
    return dict(info=info,tuning=tuning,records=records)

def summarize(records):
    out=[]
    for i in sorted({r['fold'] for r in records}):
        for cap in CAPS:
            rs=[r for r in records if r['fold']==i and r['cap']==cap]
            if not rs: continue
            row=dict(fold=i,cap=cap,site_seed_pairs=len(rs),sites=len({r['target'] for r in rs}))
            for m in METHODS:
                vals=[r['rmse'][m] for r in rs if m in r['rmse']]; row[m+'_rmse']=float(np.mean(vals)) if len(vals)==len(rs) else None
                non=[r['nonoverlap_rmse'][m] for r in rs if m in r.get('nonoverlap_rmse',{})]; row[m+'_nonoverlap_rmse']=float(np.mean(non)) if len(non)==len(rs) else None
                for b in ('local_ridge','fed_global','persistence'):
                    pairs=[(r['rmse'][m],r['rmse'][b]) for r in rs if m in r['rmse'] and b in r['rmse']]
                    if len(pairs)==len(rs):
                        a,z=np.array(pairs).T; row[f'{m}_vs_{b}_wins']=int(np.sum(a<z)); row[f'{m}_vs_{b}_gain_pct']=float(100*(z.mean()-a.mean())/z.mean()) if z.mean()>0 else None
                    else: row[f'{m}_vs_{b}_wins']=None; row[f'{m}_vs_{b}_gain_pct']=None
            out.append(row)
    return out

def bootstrap(records,draws=500,block=7):
    """Joint calendar moving-block bootstrap, conditional on fitted models.
    Resample common calendar days across sites; average seeds, not independent replicates.
    A draw with zero scored rows at any matched site is discarded and counted.
    """
    output=[]
    for fold in sorted({r['fold'] for r in records}):
        for cap in CAPS:
            rs=[r for r in records if r['fold']==fold and r['cap']==cap]
            if not rs: continue
            days=sorted({day for r in rs for d in r['daily'].values() for day in d}); calendar=pd.date_range(days[0],days[-1],freq='D').strftime('%Y-%m-%d').tolist(); D=len(calendar)
            if D<2*block: continue
            # Shared draws across all methods and matched sites/seeds.
            gen=rng('bootstrap',fold,cap); ix=np.array([np.concatenate([np.arange(s,s+block) for s in gen.integers(0,D-block+1,size=math.ceil(D/block))])[:D] for _ in range(draws)])
            weights=np.array([np.bincount(a,minlength=D) for a in ix]); methods=[m for m in METHODS if all(m in r['daily'] for r in rs)]
            base=np.array([[next(iter(r['daily'].values())).get(day,[0.,0])[1] for day in calendar] for r in rs]); den=weights@base.T; valid=(den>0).all(1)
            if not valid.any(): continue
            boot={}
            for m in methods:
                e=np.array([[r['daily'][m].get(day,[0.,0])[0] for day in calendar] for r in rs]); boot[m]=np.sqrt((weights[valid]@e.T)/den[valid]).mean(1)
            for a,b in [('prox_n','local_ridge'),('prox_compat','local_ridge'),('selected','local_ridge'),('selected','fed_global'),('selected','persistence'),('fed_sgd','local_ridge')]:
                if a not in boot or b not in boot: continue
                v=boot[b]-boot[a]; point=np.mean([r['rmse'][b]-r['rmse'][a] for r in rs]); q=np.quantile(v,[.025,.975]); output.append(dict(fold=fold,cap=cap,method=a,baseline=b,mean_gain=float(point),low=float(q[0]),high=float(q[1]),draws=int(valid.sum()),requested=draws,block_days=block))
    return output

def write_csv(p,rows):
    if not rows: return
    with p.open('w',encoding='utf-8',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--dataset',choices=FOLDS,required=True); ap.add_argument('--phase',choices=('freeze','audit','test'),required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--plan-sha256'); ap.add_argument('--accept-retrospective-test',action='store_true'); args=ap.parse_args()
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v12c_plan.json'; current=plan(args.dataset)
    if args.phase=='freeze':
        if pp.exists(): raise FileExistsError('Plan exists; use another folder')
        atomic(pp,current); print('FROZEN PLAN:',pp,'\nSHA256:',sha(pp)); return
    if not args.dataset_dir or not args.plan_sha256 or not args.accept_retrospective_test: ap.error('requires dataset-dir, plan-sha256, accept-retrospective-test')
    if sha(pp)!=args.plan_sha256 or read(pp)!=json.loads(json.dumps(current)): raise ValueError('Frozen plan mismatch')
    st=load_do(args.dataset_dir) if args.dataset=='do' else load_bdg(args.dataset_dir); infos=coverage(st,args.dataset,current['sites']); atomic(out/'coverage.json',infos)
    for i in range(2): print('Fold',i,'eligible targets',sum(a['eligible'] for a in infos if a['fold']==i),'/',len(current['sites']),flush=True)
    if args.phase=='audit': return
    if any(not any(a['eligible'] and a['fold']==i for a in infos) for i in range(2)): raise ValueError('No eligible targets in a fold; inspect coverage.json. Do not silently change dates.')
    core=original_core(); cache={}; ck=out/'checkpoints'; ck.mkdir(exist_ok=True); allrows=[]; eligible=[a for a in infos if a['eligible']]
    for j,info in enumerate(eligible):
        cp=ck/f"fold{info['fold']}_{info['target']}.json"
        if cp.exists():
            result=read(cp)
            if result['plan_sha256']!=sha(pp) or result['info']!=info: raise ValueError('Checkpoint mismatch '+str(cp))
        else:
            result=evaluate_target(st,args.dataset,info,core,cache); result['plan_sha256']=sha(pp); atomic(cp,result)
        allrows+=result['records']; print(f"{j+1}/{len(eligible)} targets, fold {info['fold']} {info['target']}: {len(result['records'])} scenarios",flush=True)
    if len({(r['fold'],r['target'],r['seed'],r['cap']) for r in allrows})!=len(allrows): raise ValueError('Duplicate record')
    rows=summarize(allrows); ci=bootstrap(allrows); write_csv(out/'v12c_summary.csv',rows); write_csv(out/'v12c_bootstrap.csv',ci)
    # Checkpoints retain daily errors and validation selections; summary result is compact.
    atomic(out/'v12c_results.json',dict(protocol=current['protocol'],plan_sha256=sha(pp),coverage=infos,records=[{k:v for k,v in r.items() if k!='daily'} for r in allrows],summary=rows,bootstrap=ci))
    print('SAVED',out,'scenarios',len(allrows),flush=True)
if __name__=='__main__': main()
