"""Pilot: sum-only empirical-Bayes twin personalization vs baselines, BDG2, donor-only cold start.
Target site held out entirely from donor statistics (mu/sd, regional model, hyperparameters).
Donor statistics used by EB are exactly sums over donors: A_k, b_k, n_k, n_k*theta_k*, M_k, sigma_k^2."""
import numpy as np, pickle, pandas as pd
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7; ALPHA=0.1
NL=[0,5,10,20,50,100]; SEEDS=range(10); PER_D=250
LAMG=[0.01,0.1,1,10,100]
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
R=np.eye(D+1); R[-1,-1]=0
def psd(M,floor=0.0):
    M=(M+M.T)/2; w,V=np.linalg.eigh(M); return (V*np.maximum(w,floor))@V.T
rows=[]
for tgt in good:
    donors=[s for s in good if s!=tgt]
    for seed in SEEDS:
        rg=np.random.default_rng(seed*7+good.index(tgt))
        def samp(s,ms,n):
            a=np.vstack([data[(s,m)] for m in ms]); return a[rg.choice(len(a),min(n,len(a)),replace=False)]
        dd={s:samp(s,range(12),PER_D*12) for s in donors}
        mu=np.vstack([v[:,:D] for v in dd.values()]).mean(0); sd=np.vstack([v[:,:D] for v in dd.values()]).std(0)
        Zs={s:Zf(v,mu,sd) for s,v in dd.items()}; ys={s:v[:,D] for s,v in dd.items()}
        A={s:Zs[s].T@Zs[s] for s in donors}; b={s:Zs[s].T@ys[s] for s in donors}; n={s:len(ys[s]) for s in donors}
        N=sum(n.values()); AT=sum(A.values()); bT=sum(b.values())
        thT=np.linalg.solve(AT/N+ALPHA*R,bT/N)             # round 1 regional
        Ari={s:np.linalg.inv(A[s]+n[s]*ALPHA*R) for s in donors}; ths={s:Ari[s]@b[s] for s in donors}
        th0=sum(n[s]*ths[s] for s in donors)/N               # round 1 weighted mean
        s2={s:float(np.sum((ys[s]-Zs[s]@ths[s])**2)/(n[s]-D-1)) for s in donors}; s2bar=np.mean(list(s2.values()))
        M=sum(np.outer(ths[s]-th0,ths[s]-th0)-s2[s]*(Ari[s]@A[s]@Ari[s]) for s in donors)/len(donors)   # round 2
        Sfull=psd(M); Sdiag=np.diag(np.maximum(np.diag(M),1e-8)); tau2=max(np.trace(M)/(D+1),1e-8); Siso=tau2*np.eye(D+1)
        tt=np.vstack([data[(tgt,m)] for m in range(12,24)]); Zt=Zf(tt,mu,sd); yt=tt[:,D]
        lab=samp(tgt,range(12),max(NL)); 
        for nl in NL:
            Zl=Zf(lab[:nl],mu,sd); yl=lab[:nl,D]; out={}
            out['regional']=thT
            if nl>0:
                out['local']=np.linalg.solve(Zl.T@Zl/nl+ALPHA*R+1e-6*np.eye(D+1),Zl.T@yl/nl)
                for lam in LAMG:
                    out['lam%g'%lam]=np.linalg.solve(Zl.T@Zl/nl+ALPHA*R+lam*np.eye(D+1),Zl.T@yl/nl+lam*thT)
                # tuned lambda by LOO on the labels (closed form via refits), n>=10
                if nl>=10:
                    best=None
                    for lam in LAMG:
                        e=0
                        for i in range(nl):
                            m=np.ones(nl,bool); m[i]=False; Zi,yi=Zl[m],yl[m]
                            w=np.linalg.solve(Zi.T@Zi/(nl-1)+ALPHA*R+lam*np.eye(D+1),Zi.T@yi/(nl-1)+lam*thT)
                            e+=(Zl[i]@w-yl[i])**2
                        if best is None or e<best[0]: best=(e,lam)
                    out['tuned']=out['lam%g'%best[1]]
                else: out['tuned']=out['lam1']
                for nm,S in [('eb_full',Sfull),('eb_diag',Sdiag),('eb_iso',Siso)]:
                    P=np.linalg.inv(S+1e-9*np.eye(D+1))
                    out[nm]=np.linalg.solve(Zl.T@Zl/s2bar+P,Zl.T@yl/s2bar+P@thT); out[nm+'_m0']=np.linalg.solve(Zl.T@Zl/s2bar+P,Zl.T@yl/s2bar+P@th0)
            else:
                for k in ['local','tuned','eb_full','eb_diag','eb_iso']+['lam%g'%l for l in LAMG]: out[k]=thT if k!='local' else None
                out['eb_full']=out['eb_diag']=out['eb_iso']=thT
                out['local']=None
            for k,w in out.items():
                if w is None: continue
                rows.append(dict(target=tgt,seed=seed,n=nl,method=k,rmse=float(np.sqrt(np.mean((Zt@w-yt)**2)))))
df=pd.DataFrame(rows); df.to_csv('eb_pilot_results_ridgefix.csv',index=False)
t=df.groupby(['n','method']).rmse.mean().unstack()
print(t.round(3).T.to_string())
# paired per-target comparison (mean over seeds) at each n
for nl in NL[1:]:
    p=df[df.n==nl].groupby(['target','method']).rmse.mean().unstack()
    for ref in ['regional','local','lam1','tuned']:
        d=p[ref]-p['eb_diag']; print('n=%d eb_diag vs %s: wins %d/15, mean diff %.3f'%(nl,ref,(d>0).sum(),d.mean()))

