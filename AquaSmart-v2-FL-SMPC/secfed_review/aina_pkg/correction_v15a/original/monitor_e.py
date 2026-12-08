"""E-value fleet monitor with secure-sum merging. Site e-processes from standardized monthly residual means; fleet statistic = secure sum of site e-values (arithmetic mean = valid merge);
site flags E_k >= K/alpha (union bound), flag count by secure sum. Burn-in months 13-18, shifts from month 19. Plaintext vs secure sums compared."""
import numpy as np, pickle, pandas as pd, sys
from secagg import secure_sum
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7; ALPHA=0.1
R=np.eye(D+1); R[-1,-1]=0
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
INFL=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
DELTAS=np.array([-4,-2,-1,-.5,.5,1,2,4.]); CAP=1e4; A_LEVEL=0.05; K=len(good)
BURN=6; rows=[]; maxdiff=0; nsec=0
def agg(vals,secure):
    global maxdiff,nsec
    p=float(np.sum(vals))
    if not secure: return p
    r=secure_sum({i:[float(v)] for i,v in enumerate(vals)},S=10**9,M=1e6)[0]; maxdiff=max(maxdiff,abs(r-p)); nsec+=1; return r
for seed in range(10):
    rg=np.random.default_rng(900+seed)
    tr={s:np.vstack([data[(s,m)] for m in range(12)]) for s in good}; tr={s:v[rg.choice(len(v),3000,replace=False)] for s,v in tr.items()}
    allx=np.vstack([v[:,:D] for v in tr.values()]); mu=allx.mean(0); sd=allx.std(0)
    A=sum(Zf(v,mu,sd).T@Zf(v,mu,sd) for v in tr.values()); b=sum(Zf(v,mu,sd).T@v[:,D] for v in tr.values()); N=sum(len(v) for v in tr.values())
    th=np.linalg.solve(A/N+0.1*R,b/N)
    for scen,delta in [('none',0.0),('fleet',0.3),('fleet',1.0),('single',0.3),('single',1.0),('few',0.3),('few',1.0)]:
        aff={'none':[],'fleet':good,'single':[good[seed%15]],'few':[good[(seed+i*3)%15] for i in range(3)]}[scen]
        u={s:[] for s in good}
        for m in range(12,24):
            for s in good:
                a=data[(s,m)]; r_=Zf(a,mu,sd)@th-a[:,D]
                if s in aff and m>=18: r_=r_-delta
                u[s].append(r_.mean())
        ref={s:(np.mean(u[s][:BURN]),max(np.std(u[s][:BURN],ddof=1)*INFL,0.02)) for s in good}
        logE={s:np.zeros(len(DELTAS)) for s in good}
        first=None; firstF=None
        for mi in range(BURN,12):
            Ek={}
            for s in good:
                z=(u[s][mi]-ref[s][0])/ref[s][1]
                logE[s]+=DELTAS*z-DELTAS**2/2
                Ek[s]=min(CAP,float(np.mean(np.exp(np.minimum(logE[s],50)))))
            for secure in (False,True):
                if secure and not (scen in('none','single','few') and seed<3 or scen=='fleet' and seed<2): continue
                ebar=agg([Ek[s] for s in good],secure)/K
                alarm=ebar>=1/A_LEVEL
                F=agg([1.0 if Ek[s]>=K/A_LEVEL else 0.0 for s in good],secure) if alarm else 0
                if not secure:
                    rows.append(dict(seed=seed,scen=scen,delta=delta,month=mi+13,post=mi+13>=19,alarm=alarm,F=F,hit=sum(Ek[s]>=K/A_LEVEL for s in aff),nAff=len(aff),ebar=ebar))
df=pd.DataFrame(rows); df.to_csv('monitor_e_results_infl%g.csv'%INFL,index=False)
print('INFL',INFL,'secure rounds',nsec,'max |secure-plain| %.2e'%maxdiff)
# per run summaries
g=[]
for (scen,delta,seed),d in df.groupby(['scen','delta','seed']):
    a=d[d.alarm]; first=a.month.min() if len(a) else np.nan
    f=a.iloc[0] if len(a) else None
    g.append(dict(scen=scen,delta=delta,alarmed=len(a)>0,delay=first-19+1 if len(a) else np.nan,fleet_attr=(f.F>=K/2) if f is not None else np.nan,site_attr_ok=(f.F>=1 and f.F<K/2) if f is not None else np.nan,
                  hitfrac=(d[d.month==d.month.max()].hit.iloc[0]/d.nAff.iloc[0]) if d.nAff.iloc[0] else np.nan, falseflags=(d[d.month==d.month.max()].F.iloc[0] - d[d.month==d.month.max()].hit.iloc[0])))
G=pd.DataFrame(g); print(G.groupby(['scen','delta']).agg(runs=('alarmed','size'),alarm_rate=('alarmed','mean'),delay=('delay','mean'),first_alarm_fleetwide=('fleet_attr','mean'),first_alarm_sitelevel=('site_attr_ok','mean'),hit_last=('hitfrac','mean'),false_flags_last=('falseflags','mean')).round(3).to_string())
