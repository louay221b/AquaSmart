"""V15A state-space V2, no privacy noise. All donor statistics computed locally."""
import numpy as np
D=7; P=8; ALPHA=.1; SCALE=10**12; R=np.diag([1.]*D+[0.]); IU=np.triu_indices(P)
PHASES=(('means',7),('variance',7),('R1',44),('noise',2),('R2',16))
def design(a,mu,sd): return np.c_[(a[:,:D]-mu)/sd,np.ones(len(a))]
def scale(v):
    if np.any(v<=0): raise ValueError('Invalid scaler variance')
    return np.sqrt(v)
def sym(v):
    A=np.zeros((P,P)); A[IU]=v; return A+A.T-np.diag(np.diag(A))
def blocks(rows,months):
    if rows.ndim!=2 or rows.shape[1]!=9 or not np.isfinite(rows).all() or set(rows[:,8])!=set(months): raise ValueError('Invalid monthly rows')
    return [rows[rows[:,8]==m,:8] for m in months]
def local(rows,mu,sd):
    st=[]
    for a in blocks(rows,range(12)):
        Z=design(a,mu,sd); y=a[:,D]; n=len(y)
        if n<=P: raise ValueError('Insufficient monthly rows')
        A=Z.T@Z; inv=np.linalg.inv(A+n*ALPHA*R); th=inv@(Z.T@y)
        Zc=Z*np.minimum(1,6/np.linalg.norm(Z,axis=1))[:,None]; yc=np.clip(y-5,-5,5)
        st.append(dict(n=n,th=th,S=inv@A@inv,rss=float(np.sum((y-Z@th)**2)),dof=n-P,Ac=Zc.T@Zc,bc=Zc.T@yc))
    return st
def r1(st,N): return np.r_[sum(v['Ac'] for v in st)[IU],sum(v['bc'] for v in st)]/N
def model(v):
    th=np.linalg.solve(sym(v[:36])+ALPHA*R,v[36:]); th[-1]+=5; return th
def noise(st,K):
    v=sum(x['rss'] for x in st)/sum(x['dof'] for x in st); return np.array([v,v*v])/K
def decode_noise(v):
    s2=float(v[0]); var=float(v[1]-s2*s2)
    if s2<=0 or var < -1e-8: raise ValueError('Invalid noise moments')
    return s2,max(4+2*s2*s2/max(var,1e-12),5.)
def r2(st,th,s2,K):
    M=sum(np.square(v['th']-th)-s2*np.diag(v['S']) for v in st)/(12*K)
    Q=sum(np.square(v['th']-u['th'])-s2*np.diag(v['S']+u['S']) for u,v in zip(st,st[1:]))/(11*K)
    return np.r_[M,Q]
def result(mu,sd,a,b,c):
    s2,nu0=decode_noise(b); return dict(mean=mu.tolist(),sd=sd.tolist(),model=model(a).tolist(),noise=s2,nu0=nu0,prior_diag=np.maximum(c[:8],1e-8).tolist(),drift_diag=np.maximum(c[8:],1e-8).tolist())
def plain(rows):
    pool=np.vstack(list(rows.values())); N=len(pool); K=len(rows); mu=pool[:,:D].mean(0); sd=pool[:,:D].std(0); st=[local(a,mu,sd) for a in rows.values()]; a=sum(r1(v,N) for v in st); b=sum(noise(v,K) for v in st); c=sum(r2(v,model(a),decode_noise(b)[0],K) for v in st); return result(mu,sd,a,b,c)
