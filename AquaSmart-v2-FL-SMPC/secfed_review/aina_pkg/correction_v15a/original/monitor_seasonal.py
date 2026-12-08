"""E-value monitor with a leave-one-month-out (LOMO) seasonal residual profile built from per-month secure sums. No tuned inflation.
Pre-specified variants: (N) no seasonal removal, per-site burn-in sd; (S) seasonal removal, per-site burn-in sd; (P) seasonal removal, burn-in variance shrunk to the fleet pool (nu0=6).
Months 1-12 train, 13-18 burn-in, shifts from month 19. 30 seeds, 340 sampled rows per site-month."""
import numpy as np, pickle, pandas as pd
from secagg import secure_sum
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7; P=D+1; K=len(good); R=np.eye(P); R[-1,-1]=0
iu=np.triu_indices(P); DELTAS=np.array([-4,-2,-1,-.5,.5,1,2,4.]); CAP=1e4; ALPHA=0.05; NU0=6; NR=340; SEEDS=30
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
def sym(v): M=np.zeros((P,P)); M[iu]=v; return M+M.T-np.diag(np.diag(M))
rows=[]; secure_diff=None
for seed in range(SEEDS):
    rg=np.random.default_rng(5000+seed)
    sm={(s,m):data[(s,m)][rg.choice(len(data[(s,m)]),NR,replace=False)] for s in good for m in range(24)}
    tr=np.vstack([sm[(s,m)][:,:D] for s in good for m in range(12)]); mu=tr.mean(0); sd=tr.std(0)
    Z={k:Zf(v,mu,sd) for k,v in sm.items()}; Y={k:v[:,D] for k,v in sm.items()}
    A={k:Z[k].T@Z[k] for k in Z}; b={k:Z[k].T@Y[k] for k in Z}; n=NR
    # per-month fleet totals (12 sum rounds); optionally via the real secure sum
    totA={m:sum(A[(s,m)] for s in good) for m in range(12)}; totb={m:sum(b[(s,m)] for s in good) for m in range(12)}
    if seed==0:
        mx=0
        for m in range(12):
            r=secure_sum({i:list(A[(s,m)][iu])+list(b[(s,m)]) for i,s in enumerate(good)},S=10**9,M=1e6)
            mx=max(mx,np.max(np.abs(np.array(r[:36])-totA[m][iu])),np.max(np.abs(np.array(r[36:])-totb[m])))
        secure_diff=mx
    ATall=sum(totA.values()); bTall=sum(totb.values()); N=12*K*n
    th=np.linalg.solve(ATall/N+0.1*R,bTall/N)
    prof={}
    for m in range(12):
        t_=np.linalg.solve((ATall-totA[m])/(N-K*n)+0.1*R,(bTall-totb[m])/(N-K*n))
        for s in good: prof[(s,m)]=float(np.mean(Z[(s,m)]@t_-Y[(s,m)]))
    for scen,delta in [('none',0.0),('fleet',0.3),('fleet',1.0),('single',0.3),('single',1.0),('few',0.3),('few',1.0)]:
        aff={'none':[],'fleet':good,'single':[good[seed%15]],'few':[good[(seed+i*3)%15] for i in range(3)]}[scen]
        u={s:np.array([np.mean(Z[(s,m)]@th-Y[(s,m)])-(delta if (s in aff and m>=18) else 0) for m in range(12,24)]) for s in good}
        for var in 'NSP':
            d={s:(u[s]-np.array([prof[(s,c)] for c in range(12)]) if var!='N' else u[s]) for s in good}
            mean0={s:d[s][:6].mean() for s in good}; v0={s:d[s][:6].var(ddof=1) for s in good}; vp=np.mean(list(v0.values()))
            sig={s:np.sqrt(max(v0[s] if var!='P' else (5*v0[s]+NU0*vp)/(5+NU0),1e-8)) for s in good}
            logE={s:np.zeros(len(DELTAS)) for s in good}; first=None; Flast=hit=0
            for mi in range(6,12):
                Ek={}
                for s in good:
                    z=(d[s][mi]-mean0[s])/sig[s]; logE[s]+=DELTAS*z-DELTAS**2/2
                    Ek[s]=min(CAP,float(np.mean(np.exp(np.minimum(logE[s],50)))))
                if first is None and np.mean(list(Ek.values()))>=1/ALPHA: first=mi-6+1
                flags=[s for s in good if Ek[s]>=K/ALPHA]; Flast=len(flags); hit=sum(s in aff for s in flags)
            rows.append(dict(seed=seed,scen=scen,delta=delta,var=var,alarm=first is not None,delay=first if first else np.nan,flags=Flast,hit=hit,nAff=len(aff)))
df=pd.DataFrame(rows); df.to_csv('monitor_seasonal_results.csv',index=False)
print('secure per-month sums (12 rounds, seed 0) max |secure-plain| %.2e'%secure_diff)
g=df.groupby(['var','scen','delta']).agg(runs=('alarm','size'),alarm=('alarm','mean'),delay=('delay','mean'),flags_end=('flags','mean'),hits_end=('hit','mean'),nAff=('nAff','first')).round(3)
g['hit_frac']=(g.hits_end/g.nAff).round(2); print(g.drop(columns=['hits_end']).to_string())
