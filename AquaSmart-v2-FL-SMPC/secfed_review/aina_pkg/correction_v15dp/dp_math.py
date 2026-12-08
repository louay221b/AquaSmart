"""Row replacement DP within public fixed site/month strata. Monthly joint Gram.
All released quantities are post-processing of one noisy vector per stratum.
Public scaling and bounded PSD projection define a NEW estimator, not V15C equivalence.
"""
import numpy as np
from ss_math import D,P,R,ALPHA
MU=np.array([15.,10.,0.,0.,0.,0.,9.]); SD=np.array([30.,30.,10.,1.,1.,1.,10.]); B=6.; Y=5.; DELTA=1e-5
J=P+1; I=np.triu_indices(J); OFF=np.where(I[0]==I[1],1.,np.sqrt(2.)); DIM=len(OFF)
PHASES=(('R1',44),('noise',2),('R2',16)); IU=np.triu_indices(P); SCALE=10**12
EPS=(5.,2.,1.,.5,.1)
def sensitivity(n): return 2*(B*B+Y*Y)/n
def rho(eps,delta=DELTA):
    l=np.log(1/delta); return (eps/(np.sqrt(l+eps)+np.sqrt(l)))**2
def sigma(n,eps,delta=DELTA): return sensitivity(n)/np.sqrt(2*rho(eps,delta))
def stat(a):
    z=np.c_[(a[:,:D]-MU)/SD,np.ones(len(a))]; z*=np.minimum(1,B/np.maximum(np.linalg.norm(z,axis=1),1e-15))[:,None]
    u=np.c_[z,np.clip(a[:,D]-5,-Y,Y)]; return (u.T@u/len(a))[I]*OFF
def project(v):
    A=np.zeros((J,J)); A[I]=v/OFF; A=A+A.T-np.diag(np.diag(A)); eig,U=np.linalg.eigh(A); return (U*np.clip(eig,0, B*B+Y*Y))@U.T
def fit(A,b):
    H=A+ALPHA*R; eig,U=np.linalg.eigh(H); return (U*(1/np.maximum(eig,.01)))@U.T@b

def local(rows,eps,rng):
    out=[]
    for m in range(12):
        a=rows[rows[:,8]==m]; n=len(a)
        if n<=P: raise ValueError('Public monthly count too small')
        v=stat(a)
        if eps is not None: v=v+rng.normal(0,sigma(n,eps),DIM)
        G=project(v); A=G[:P,:P]; b=G[:P,P]; c=G[P,P]; t=fit(A,b); t*=min(1,10/max(np.linalg.norm(t),1e-15)); residual=float(np.clip((c-2*t@b+t@A@t)*n/(n-P),.01,100))
        t[-1]+=5
        # Approximate correction for finite monthly sample sizes, not for DP perturbations.
        H=A+ALPHA*R; eig,U=np.linalg.eigh(H); inv=(U*(1/np.maximum(eig,.01)))@U.T
        out.append(dict(n=n,A=A,b=b,t=t,S=np.diag(inv@A@inv)/n,s2=residual))
    return out

def r1(st,N): return np.r_[sum(x['n']*x['A'] for x in st)[IU],sum(x['n']*x['b'] for x in st)]/N
def regional(v):
    A=np.zeros((P,P)); A[IU]=v[:36]; A=A+A.T-np.diag(np.diag(A)); t=fit(A,v[36:]); t*=min(1,10/max(np.linalg.norm(t),1e-15)); t[-1]+=5; return t

def noise(st,K):
    s=float(np.average([x['s2'] for x in st],weights=[x['n']-P for x in st])); return np.array([s,s*s])/K

def decode_noise(v):
    s=float(np.clip(v[0],.01,100)); nu=float(np.clip(4+2*s*s/max(v[1]-s*s,1e-12),5,1000)); return s,nu

def r2(st,t,s,K):
    M=np.mean([np.square(x['t']-t)-s*x['S'] for x in st],axis=0)
    Q=np.mean([np.square(x['t']-y['t'])-s*(x['S']+y['S']) for y,x in zip(st,st[1:])],axis=0)
    return np.r_[np.clip(M,-100,100),np.clip(Q,-100,100)]/K

def result(a,b,c):
    s,nu=decode_noise(b); return dict(mean=MU.tolist(),sd=SD.tolist(),model=regional(a).tolist(),noise=s,nu0=nu,prior_diag=np.clip(c[:8],1e-8,100).tolist(),drift_diag=np.clip(c[8:],1e-8,100).tolist())
def simulate(rows,eps,rng):
    st=[local(rows[k],eps,rng) for k in sorted(rows)]; N=sum(map(len,rows.values())); K=len(st); a=sum(r1(x,N) for x in st); b=sum(noise(x,K) for x in st); c=sum(r2(x,regional(a),decode_noise(b)[0],K) for x in st); return result(a,b,c)
