"""Leakage evaluation: (A) active roster-differencing attack on the real secure sum (static Gram release vs randomized FedAvg update) and the single-use release policy;
(B) what a recovered contribution reveals (Gram vs model update); (C) utility of Gaussian-noised sufficient statistics (record-level DP by distributed noise)."""
import numpy as np, pickle, pandas as pd, math
from secagg import secure_sum, Site
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7; P=D+1; R=np.eye(P); R[-1,-1]=0; ALPHA=0.1
iu=np.triu_indices(P)
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
rg=np.random.default_rng(1)
# ---------- session data (target Bear held out, 14 donors) ----------
tgt=good[0]; donors=[s for s in good if s!=tgt]
def draw(s,r,k=3000):
    v=np.vstack([data[(s,m)] for m in range(12)]); return v[r.choice(len(v),k,replace=False)]
dd={s:draw(s,rg) for s in donors}
allx=np.vstack([v[:,:D] for v in dd.values()]); mu=allx.mean(0); sd=allx.std(0)
Zs={s:Zf(v,mu,sd) for s,v in dd.items()}; ys={s:v[:,D] for s,v in dd.items()}
A={s:Zs[s].T@Zs[s] for s in donors}; b={s:Zs[s].T@ys[s] for s in donors}; n={s:3000 for s in donors}; c={s:ys[s]@ys[s] for s in donors}
gram={i:list(A[s][iu])+list(b[s])+[n[s],c[s]] for i,s in enumerate(donors)}; K=len(donors)
# ---------- (A) active roster-differencing attack ----------
S,Mb=10**9,1e7
def attack(vecs,policy):
    errs=[]; refused=0
    for j in range(K):
        sites={i:Site(i) for i in range(K)}
        sid='gram-v1' if policy else None
        s1=np.array(secure_sum(vecs,S=S,M=Mb,sites=sites,stat_id=sid))
        rest={i:v for i,v in vecs.items() if i!=j}
        try:
            s2=np.array(secure_sum(rest,S=S,M=Mb,sites=sites,stat_id=sid)); est=s1-s2; tru=np.array(vecs[j]); errs.append(np.max(np.abs(est-tru))/np.max(np.abs(tru)))
        except PermissionError: refused+=1
    return errs,refused
e,ref=attack(gram,False); print('(A) Gram release, no policy: sites recovered exactly',len(e),'/',K,'max rel err %.1e'%max(e))
e,ref=attack(gram,True); print('(A) Gram release, single-use policy: attack refused for',ref,'/',K,'sites')
# randomized FedAvg local update (mini-batch SGD) from a common global model
thT=np.linalg.solve(sum(A.values())/sum(n.values())+ALPHA*R,sum(b.values())/sum(n.values()))
def local_update(s,seed,th0):
    r=np.random.default_rng(seed); th=th0.copy(); Z,y=Zs[s],ys[s]
    for ep in range(5):
        idx=r.permutation(len(y))
        for k in range(0,len(y),64):
            bi=idx[k:k+64]; g=Z[bi].T@(Z[bi]@th-y[bi])/len(bi)+ALPHA*(R@th); th-=0.02*g
    return th
th0=thT+0.5*np.random.default_rng(3).normal(size=P)*0  # global model of the round
Nn=sum(n.values()); errs=[]; errs_det=[]
for j in range(K):
    run1={i:local_update(donors[i],100+i,thT) for i in range(K)}           # round with all sites
    run2={i:local_update(donors[i],900+i,thT) for i in range(K) if i!=j}   # attacker reruns the round without j (fresh local randomness)
    s1=sum(n[donors[i]]/Nn*run1[i] for i in range(K)); s2=sum(n[donors[i]]/Nn*run2[i] for i in run2)
    uj=n[donors[j]]/Nn*run1[j]; errs.append(np.linalg.norm((s1-s2)-uj)/np.linalg.norm(uj))
print('(A) FedAvg mini-batch-SGD update, rerun with fresh local randomness: median relative recovery error %.2f (min %.2f, max %.2f); deterministic local update would be exact'%(np.median(errs),min(errs),max(errs)))
# ---------- (B) what a recovered contribution reveals ----------
rows=[]
for i,s in enumerate(donors):
    zbar=Zs[s][:,:D].mean(0); ybar=ys[s].mean(); th=np.linalg.solve(A[s]+1e-6*np.eye(P),b[s])
    est_ybar_update=th[-1]   # update-only adversary: fleet feature mean is 0 after donor standardization -> intercept
    zbar_gram=A[s][-1,:D]/n[s]; ybar_gram=b[s][-1]/n[s]; yvar_gram=c[s]/n[s]-ybar_gram**2
    rows.append(dict(site=s,ybar_err_update=abs(est_ybar_update-ybar),ybar_err_gram=abs(ybar_gram-ybar),zbar_norm=np.linalg.norm(zbar),zbar_err_update=np.linalg.norm(zbar),zbar_err_gram=np.linalg.norm(zbar_gram-zbar),yvar=ys[s].var(),yvar_err_gram=abs(yvar_gram-ys[s].var())))
B=pd.DataFrame(rows); B.to_csv('leakage_content_fix.csv',index=False)
print('(B) site mean log-load error: update-only adversary median %.3f (max %.3f), Gram adversary %.1e'%(B.ybar_err_update.median(),B.ybar_err_update.max(),B.ybar_err_gram.max()))
print('(B) site feature-mean vector error (sd units): update-only median %.3f (max %.3f), Gram %.1e; site label std median %.2f, Gram recovers label variance to %.1e'%(B.zbar_err_update.median(),B.zbar_err_update.max(),B.zbar_err_gram.max(),np.sqrt(B.yvar).median(),B.yvar_err_gram.max()))
# ---------- (C) noisy sufficient statistics ----------
Bn,Yb,DEL=6.0,5.0,1e-5
def sigma_for(eps):
    L=math.log(1/DEL); rho=(math.sqrt(L+eps)-math.sqrt(L))**2; return math.sqrt(Bn**4+Bn**2*Yb**2)/math.sqrt(2*rho)
res=[]
for ti,tg in enumerate(good):
    dn=[s for s in good if s!=tg]
    for seed in range(10):
        r=np.random.default_rng(seed*31+ti)
        d_={s:draw(s,r) for s in dn}
        ax=np.vstack([v[:,:D] for v in d_.values()]); m_=ax.mean(0); s_=ax.std(0)
        tt=np.vstack([data[(tg,m)] for m in range(12,24)]); Zt=Zf(tt,m_,s_); yt=tt[:,D]
        def stats(clip):
            AT=np.zeros((P,P)); bT=np.zeros(P); N=0
            for s,v in d_.items():
                Z=Zf(v,m_,s_); y=v[:,D]-Yb
                if clip:
                    nr=np.linalg.norm(Z,axis=1); Z=Z*np.minimum(1,Bn/nr)[:,None]; y=np.clip(y,-Yb,Yb)
                AT+=Z.T@Z; bT+=Z.T@y; N+=len(y)
            return AT,bT,N
        for clip,eps in [(False,None),(True,None)]+[(True,e) for e in [0.1,0.5,1,2,5]]:
            AT,bT,N=stats(clip)
            if eps is not None:
                sg=sigma_for(eps); E=np.triu(r.normal(0,sg,(P,P))); E=E+np.triu(E,1).T; AT=AT+E; bT=bT+r.normal(0,sg,P)
            w,V=np.linalg.eigh((AT+AT.T)/2); AT=(V*np.maximum(w,0))@V.T
            th=np.linalg.solve(AT/N+ALPHA*R,bT/N); res.append(dict(target=tg,seed=seed,clip=clip,eps=np.inf if eps is None and clip else (0 if eps is None else eps),rmse=float(np.sqrt(np.mean((Zt@th+Yb-yt)**2)))))
C=pd.DataFrame(res); C.to_csv('leakage_dp_fix.csv',index=False)
t=C.groupby(['clip','eps']).rmse.mean(); print('(C) regional ridge RMSE: no clip/no noise %.4f | clip only %.4f'%(t[(False,0)],t[(True,np.inf)]))
for e in [5,2,1,0.5,0.1]: print('    eps=%g (delta=1e-5, noise sd %.0f on A,b): RMSE %.4f  (+%.2f%% vs clip only)'%(e,sigma_for(e),t[(True,e)],100*(t[(True,e)]/t[(True,np.inf)]-1)))
