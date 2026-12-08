"""Monitoring v2: references each site's own residual level in months 12-14 (post-deployment burn-in); shifts injected from month 18 (as in drift sim).
Fleet stat: mean standardized deviation Zbar; site flag: |z_k - Zbar|>c; flags summed securely. Plaintext simulation of the sum-only quantities."""
import numpy as np, pickle, pandas as pd
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7
R=np.eye(D+1); R[-1,-1]=0
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
CF,CS=3.0,3.0; rows=[]
for seed in range(10):
    rg=np.random.default_rng(900+seed)
    tr={s:np.vstack([data[(s,m)] for m in range(12)]) for s in good}; tr={s:v[rg.choice(len(v),3000,replace=False)] for s,v in tr.items()}
    allx=np.vstack([v[:,:D] for v in tr.values()]); mu=allx.mean(0); sd=allx.std(0)
    A=sum(Zf(v,mu,sd).T@Zf(v,mu,sd) for v in tr.values()); b=sum(Zf(v,mu,sd).T@v[:,D] for v in tr.values()); N=sum(len(v) for v in tr.values())
    th=np.linalg.solve(A/N+0.1*R,b/N)
    for scen in ['none','fleet','single','few']:
        for delta in ([0.0] if scen=='none' else [0.3,1.0]):
            aff={'none':[],'fleet':good,'single':[good[seed%15]],'few':[good[(seed+i*3)%15] for i in range(3)]}[scen]
            u={s:[] for s in good}
            for m in range(12,24):
                for s in good:
                    a=data[(s,m)]; r_=Zf(a,mu,sd)@th-a[:,D]
                    if s in aff and m>=18: r_=r_-delta
                    u[s].append(r_.mean())
            ref={s:(np.mean(u[s][:3]),max(np.std(u[s][:3],ddof=1),0.05)) for s in good}   # burn-in months 12-14
            for mi in range(3,12):
                m=12+mi; z={s:(u[s][mi]-ref[s][0])/ref[s][1] for s in good}; zb=np.mean(list(z.values()))
                flags=[abs(z[s]-zb)>CS for s in good]
                rows.append(dict(seed=seed,scen=scen,delta=delta,month=m,post=m>=18,zb=zb,fleet=abs(zb)>CF,F=sum(flags),hit=sum(abs(z[s]-zb)>CS for s in aff),nAff=len(aff)))
df=pd.DataFrame(rows); df.to_csv('monitor2_results.csv',index=False)
for post in [False,True]:
    g=df[df.post==post].groupby(['scen','delta']).agg(fleet_flag=('fleet','mean'),flags=('F','mean'),nAff=('nAff','first'),hit=('hit','mean')); print('POST' if post else 'PRE (false alarms)'); print(g.round(3).to_string())
