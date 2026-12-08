"""Sum-only DT layer executed through the re-implemented SecFed secure aggregation vs the same computation with plaintext sums."""
import numpy as np, pickle, pandas as pd, time
from secagg import secure_sum
good,data=pickle.load(open('bdg2_cache.pkl','rb')); D=7; P=D+1; ALPHA=0.1
R=np.eye(P); R[-1,-1]=0
GRID=[1e-3,1e-2,1e-1,1,10,100]
iu=np.triu_indices(P)
def Zf(a,mu,sd): return np.column_stack(((a[:,:D]-mu)/sd,np.ones(len(a))))
def sym(v):
    M=np.zeros((P,P)); M[iu]=v; return M+M.T-np.diag(np.diag(M))
def psd(M): M=(M+M.T)/2; w,V=np.linalg.eigh(M); return (V*np.maximum(w,0))@V.T
S,Mb=10**9,1e7
cost=[]; out=[]
def agg(vecs,mode,tag):
    if mode=='plain': return list(np.sum([np.array(v) for v in vecs.values()],axis=0))
    st={}; t=time.time(); r=secure_sum(vecs,S=S,M=Mb,stats=st); cost.append(dict(round=tag,K=len(vecs),d=len(next(iter(vecs.values()))),bytes=st['bytes'],sec=time.time()-t)); return r
def run(tgt,seed,mode):
    donors=[s for s in good if s!=tgt]; rg=np.random.default_rng(seed*7+good.index(tgt))
    def samp(s,ms,n):
        a=np.vstack([data[(s,m)] for m in ms]); return a[rg.choice(len(a),min(n,len(a)),replace=False)]
    dd={s:samp(s,range(12),3000) for s in donors}
    allx=np.vstack([v[:,:D] for v in dd.values()]); mu=allx.mean(0); sd=allx.std(0)
    Zs={s:Zf(v,mu,sd) for s,v in dd.items()}; ys={s:v[:,D] for s,v in dd.items()}
    A={s:Zs[s].T@Zs[s] for s in donors}; b={s:Zs[s].T@ys[s] for s in donors}; n={s:len(ys[s]) for s in donors}; c={s:ys[s]@ys[s] for s in donors}
    Ari={s:np.linalg.inv(A[s]+n[s]*ALPHA*R) for s in donors}; th={s:Ari[s]@b[s] for s in donors}
    # round 1: A, b, n, n*theta*, c
    r1=agg({i:list(A[s][iu])+list(b[s])+[n[s]]+list(n[s]*th[s])+[c[s]] for i,s in enumerate(donors)},mode,'R1')
    AT=sym(np.array(r1[:36])); bT=np.array(r1[36:44]); N=r1[44]; th0=np.array(r1[45:53])/N
    thT=np.linalg.solve(AT/N+ALPHA*R,bT/N)
    # round 2: M_k (sym) and sigma^2
    s2={s:float(np.sum((ys[s]-Zs[s]@th[s])**2)/(n[s]-P)) for s in donors}
    r2=agg({i:list(((np.outer(th[s]-th0,th[s]-th0)-s2[s]*(Ari[s]@A[s]@Ari[s]))[iu]))+[s2[s]] for i,s in enumerate(donors)},mode,'R2')
    K=len(donors); Msum=sym(np.array(r2[:36]))/K; s2bar=r2[36]/K
    Sdiag=np.diag(np.maximum(np.diag(Msum),1e-8))
    # validation round: closed-form LOSO from released (A,b,N)
    def e(s):
        v=[]
        for a in GRID:
            t=np.linalg.solve((AT-A[s])/(N-n[s])+a*R,(bT-b[s])/(N-n[s])); v.append((c[s]-2*t@b[s]+t@A[s]@t)/n[s])
        return v
    r3=agg({i:e(s) for i,s in enumerate(donors)},mode,'LOSO'); asel=GRID[int(np.argmin(r3))]
    thA=np.linalg.solve(AT/N+asel*R,bT/N)
    tt=np.vstack([data[(tgt,m)] for m in range(12,24)]); Zt=Zf(tt,mu,sd); yt=tt[:,D]
    lab=samp(tgt,range(12),100)
    res={}
    for nl in [0,5,20,100]:
        if nl==0: w=thT
        else:
            Zl=Zf(lab[:nl],mu,sd); yl=lab[:nl,D]; Pm=np.linalg.inv(Sdiag+1e-9*np.eye(P))
            w=np.linalg.solve(Zl.T@Zl/s2bar+Pm,Zl.T@yl/s2bar+Pm@thT)
        res[nl]=float(np.sqrt(np.mean((Zt@w-yt)**2)))
    return dict(thT=thT,Sdiag=np.diag(Sdiag),s2bar=s2bar,asel=asel,rmse=res,thA=thA)
rows=[]; t0=time.time()
for tgt in good:
    for seed in range(3):
        p=run(tgt,seed,'plain'); s=run(tgt,seed,'secure')
        rows.append(dict(target=tgt,seed=seed,d_thT=np.max(np.abs(p['thT']-s['thT'])),d_Sdiag=np.max(np.abs(p['Sdiag']-s['Sdiag'])),d_s2=abs(p['s2bar']-s['s2bar']),same_alpha=p['asel']==s['asel'],
           **{'rm%d_plain'%k:p['rmse'][k] for k in p['rmse']},**{'rm%d_sec'%k:s['rmse'][k] for k in s['rmse']},**{'d_rm%d'%k:abs(p['rmse'][k]-s['rmse'][k]) for k in p['rmse']}))
    print(tgt,'done %.0fs'%(time.time()-t0),flush=True)
df=pd.DataFrame(rows); df.to_csv('secure_lifecycle_results_fix.csv',index=False); pd.DataFrame(cost).to_csv('secure_lifecycle_cost_fix.csv',index=False)
print('sessions',len(df),'secure rounds',len(cost))
print('max |theta_T diff|',df.d_thT.max(),' max |Sigma diag diff|',df.d_Sdiag.max(),' max |s2 diff|',df.d_s2.max(),' alpha same:',df.same_alpha.mean())
for k in [0,5,20,100]: print('n=%d: plain %.5f secure %.5f max|diff| %.2e'%(k,df['rm%d_plain'%k].mean(),df['rm%d_sec'%k].mean(),df['d_rm%d'%k].max()))
c=pd.DataFrame(cost); print(c.groupby('round').agg(d=('d','first'),K=('K','first'),kB=('bytes',lambda x:x.mean()/1e3),sec=('sec','mean')).round(3))
