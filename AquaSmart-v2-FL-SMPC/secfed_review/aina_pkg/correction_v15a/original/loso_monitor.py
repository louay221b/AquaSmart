"""(a) closed-form sum-only LOSO alpha selection; (b) fleet-vs-site monitoring on injected shifts (plaintext, exploratory)."""
import numpy as np, pickle, pandas as pd
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7
R=np.eye(D+1); R[-1,-1]=0
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
GRID=[1e-3,1e-2,1e-1,1,10,100]
# (a) LOSO
res=[]; maxdiff=0
for tgt in good:
    donors=[s for s in good if s!=tgt]
    for seed in range(5):
        rg=np.random.default_rng(seed+50*good.index(tgt))
        dd={s:np.vstack([data[(s,m)] for m in range(12)]) for s in donors}
        dd={s:v[rg.choice(len(v),3000,replace=False)] for s,v in dd.items()}
        allx=np.vstack([v[:,:D] for v in dd.values()]); mu=allx.mean(0); sd=allx.std(0)
        Z={s:Zf(v,mu,sd) for s,v in dd.items()}; y={s:v[:,D] for s,v in dd.items()}
        A={s:Z[s].T@Z[s] for s in donors}; b={s:Z[s].T@y[s] for s in donors}; c={s:y[s]@y[s] for s in donors}; n={s:len(y[s]) for s in donors}
        AT=sum(A.values()); bT=sum(b.values()); N=sum(n.values())
        e={a:0.0 for a in GRID}
        for s in donors:
            for a in GRID:
                th=np.linalg.solve((AT-A[s])/(N-n[s])+a*R,(bT-b[s])/(N-n[s]))
                e[a]+=(c[s]-2*th@b[s]+th@A[s]@th)/n[s]          # closed form from sums
                if s==donors[0] and seed==0:
                    maxdiff=max(maxdiff,abs((c[s]-2*th@b[s]+th@A[s]@th)/n[s]-np.mean((Z[s]@th-y[s])**2)))
        asel=min(e,key=e.get)
        tt=np.vstack([data[(tgt,m)] for m in range(12,24)]); Zt=Zf(tt,mu,sd); yt=tt[:,D]
        for a in GRID+['sel']:
            aa=asel if a=='sel' else a
            th=np.linalg.solve(AT/N+aa*R,bT/N); res.append(dict(target=tgt,seed=seed,alpha=str(a),asel=asel,rmse=float(np.sqrt(np.mean((Zt@th-yt)**2)))))
r=pd.DataFrame(res); print('closed-form vs brute-force LOSO max abs diff: %.2e'%maxdiff)
print(r.groupby('alpha').rmse.mean().round(4).to_string()); print('selected alpha counts:',r[r.alpha=='sel'].asel.value_counts().to_dict())
r.to_csv('loso_results.csv',index=False)
# (b) monitoring: fleet-wide shift vs single-site shift; residuals of deployed twin (pooled ridge on months 0-11)
rows=[]
for seed in range(10):
    rg=np.random.default_rng(900+seed)
    tr={s:np.vstack([data[(s,m)] for m in range(12)]) for s in good}; tr={s:v[rg.choice(len(v),3000,replace=False)] for s,v in tr.items()}
    allx=np.vstack([v[:,:D] for v in tr.values()]); mu=allx.mean(0); sd=allx.std(0)
    A=sum(Zf(v,mu,sd).T@Zf(v,mu,sd) for v in tr.values()); b=sum(Zf(v,mu,sd).T@v[:,D] for v in tr.values()); N=sum(len(v) for v in tr.values())
    th=np.linalg.solve(A/N+0.1*R,b/N)
    s2={s:float(np.var(Zf(v,mu,sd)@th-v[:,D])) for s,v in tr.items()}; s2bar=np.mean(list(s2.values()))   # per-site baseline residual variance (released as sum for s2bar)
    for scen in ['none','fleet','single','few']:
        for delta in ([0.0] if scen=='none' else [0.3,1.0]):
            for m in range(12,24):
                u={};mm={}
                aff={'none':[], 'fleet':good,'single':[good[seed%15]],'few':[good[(seed+i*3)%15] for i in range(3)]}[scen]
                for s in good:
                    a=data[(s,m)]; r_=Zf(a,mu,sd)@th-a[:,D]
                    if s in aff: r_=r_-delta
                    u[s]=r_.mean(); mm[s]=len(r_)
                M=sum(mm.values()); dF=sum(u[s]*mm[s] for s in good)/M
                TF=M*dF**2/s2bar
                Tk={s:mm[s]*(u[s]-dF)**2/s2[s] for s in good}
                F=sum(Tk[s]>9.0 for s in good)    # chi2_1 99.7% approx; residual autocorr makes this loose
                rows.append(dict(seed=seed,scen=scen,delta=delta,month=m,TF=TF,F=F,fleet=TF>9.0,hit=(0 if not len(aff) else sum(Tk[s]>9.0 for s in aff)),nAff=len(aff)))
df=pd.DataFrame(rows); df.to_csv('monitor_results.csv',index=False)
g=df.groupby(['scen','delta']).agg(fleet_flag=('fleet','mean'),flags=('F','mean'),aff=('nAff','first'),hit=('hit','mean')); print(g.round(3).to_string())
