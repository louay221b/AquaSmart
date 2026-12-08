"""V15A secure_lifecycle_fix mathematics, with normalized R1 payload."""
import numpy as np
D=7; P=8; ALPHA=.1; GRID=(.001,.01,.1,1.,10.,100.); CAPS=(0,5,20,100); SCALE=10**12
R=np.diag([1.]*D+[0.]); IU=np.triu_indices(P)
PHASES=(('means',7),('variance',7),('R1',54),('R2',37),('LOSO',6))
def design(rows,mu,sd): return np.c_[(rows[:,:D]-mu)/sd,np.ones(len(rows))]
def sym(x):
    A=np.zeros((P,P)); A[IU]=x; return A+A.T-np.diag(np.diag(A))
def scale(v):
    if np.any(v<=0): raise ValueError('Zero variance in V15A scaler')
    return np.sqrt(v)
def local(rows,mu,sd):
    z=design(rows,mu,sd); y=rows[:,D]; n=len(y); A=z.T@z; b=z.T@y; c=y@y
    inv=np.linalg.inv(A+n*ALPHA*R); th=inv@b; s2=float(np.sum((y-z@th)**2)/(n-P))
    return A,b,n,c,inv,th,s2
def r1(l,N):
    A,b,n,c,inv,th,s2=l; return np.r_[A[IU],b,n,n*th,c]/N
def decode1(v,N):
    a=v*N; A=sym(a[:36]); b=a[36:44]; n=a[44]; th0=a[45:53]/n
    if abs(n-N)>1e-5: raise ValueError('Count mismatch')
    return A,b,n,th0,np.linalg.solve(A/n+ALPHA*R,b/n)
def r2(l,th0):
    A,b,n,c,inv,th,s2=l; d=th-th0; return np.r_[(np.outer(d,d)-s2*(inv@A@inv))[IU],s2]
def decode2(v,K): return np.maximum(np.diag(sym(v[:36])/K),1e-8),float(v[36]/K)
def loso(l,A,b,N):
    Ak,bk,n,c,*_=l; out=[]
    for alpha in GRID:
        th=np.linalg.solve((A-Ak)/(N-n)+alpha*R,(b-bk)/(N-n)); out.append((c-2*th@bk+th@Ak@th)/n)
    return np.array(out)
def result(mu,sd,a,b,c,K,N):
    A,B,n,th0,th=decode1(a,N); diag,s2=decode2(b,K)
    if s2<=0: raise ValueError('Nonpositive noise variance')
    return dict(mean=mu.tolist(),sd=sd.tolist(),model=th.tolist(),prior_center=th0.tolist(),prior_diag=diag.tolist(),noise=s2,alpha=GRID[int(np.argmin(c))],loso_scores=(c/K).tolist())
def evaluate(prefix,test,s):
    mu=np.array(s['mean']); sd=np.array(s['sd']); th=np.array(s['model']); zt=design(test,mu,sd); yt=test[:,D]; pm=np.diag(1/(np.array(s['prior_diag'])+1e-9)); out={}
    for n in CAPS:
        if n>len(prefix): raise ValueError('Missing target labels')
        z=design(prefix[:n],mu,sd); y=prefix[:n,D]; w=th if n==0 else np.linalg.solve(z.T@z/s['noise']+pm,z.T@y/s['noise']+pm@th)
        out[str(n)]=float(np.sqrt(np.mean((zt@w-yt)**2)))
    return out
def plain(rows,prefix,test):
    pooled=np.vstack(list(rows.values())); N=len(pooled); K=len(rows); mu=pooled[:,:D].mean(0); sd=pooled[:,:D].std(0); ls=[local(v,mu,sd) for v in rows.values()]
    a=sum(r1(l,N) for l in ls); A,b,n,th0,_=decode1(a,N); q=sum(r2(l,th0) for l in ls); c=sum(loso(l,A,b,n) for l in ls); s=result(mu,sd,a,q,c,K,N); s['target_scores']=evaluate(prefix,test,s); return s
