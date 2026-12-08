"""Separate Gaussian utility simulation, fixed public scaler, fixed N and roster.
Not a cryptographic DP implementation. No unnoised outputs are authorized by this mechanism.
"""
import numpy as np
from ss_math import D,P,IU,R
MU=np.array([15.,10.,0.,0.,0.,0.,9.]); SD=np.array([30.,30.,10.,1.,1.,1.,10.]); B=6.; Y=5.; ALPHA=.1; DELTA=1e-5
EPS=(5.,2.,1.,.5,.1); OFF=np.where(IU[0]==IU[1],1.,np.sqrt(2.))
def design(a): return np.c_[(a[:,:D]-MU)/SD,np.ones(len(a))]
def stat(a,N):
    z=design(a); z*=np.minimum(1,B/np.maximum(np.linalg.norm(z,axis=1),1e-15))[:,None]; y=np.clip(a[:,D]-5,-Y,Y)
    return np.r_[(z.T@z)[IU]*OFF,z.T@y]/N

def sensitivity(N): return 2*np.sqrt(B**4+B**2*Y**2)/N

def noise_sd(N,eps):
    l=np.log(1/DELTA); rho=(eps/(np.sqrt(l+eps)+np.sqrt(l)))**2
    return sensitivity(N)/np.sqrt(2*rho)

def fit(v):
    A=np.zeros((P,P)); A[IU]=v[:36]/OFF; A=A+A.T-np.diag(np.diag(A)); H=A+ALPHA*R
    eig,U=np.linalg.eigh(H); H=(U*np.maximum(eig,.01))@U.T; th=np.linalg.solve(H,v[36:]); th[-1]+=5; return th

def study(rows,test,seeds):
    N=sum(map(len,rows.values())); K=len(rows); total=sum(stat(v,N) for v in rows.values()); Z=design(test); y=test[:,D]; rmse=lambda t:float(np.sqrt(np.mean((Z@t-y)**2))); base=rmse(fit(total)); out=[]
    for eps in EPS:
        sd=noise_sd(N,eps)
        for seed in seeds:
            rg=np.random.default_rng(seed); shares=rg.normal(0,sd/np.sqrt(K),(K,len(total))); score=rmse(fit(total+shares.sum(0)))
            out.append(dict(epsilon=eps,delta=DELTA,seed=seed,N=N,K=K,sensitivity=sensitivity(N),aggregate_noise_sd=sd,rmse=score,clipped_reference_rmse=base,relative_change=(score/base-1)))
    return out
