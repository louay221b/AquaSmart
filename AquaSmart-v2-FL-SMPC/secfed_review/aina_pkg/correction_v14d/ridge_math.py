"""Weighted normal equations; intercept is unregularized."""
import numpy as np

def statistics(x,y,N):
    z=np.c_[x,np.ones(len(y))]; k=z.shape[1]
    return np.r_[(z.T@z/N)[np.triu_indices(k)],z.T@y/N]

def solve_stats(s,k,alpha):
    if alpha<=0 or len(s)!=k*(k+1)//2+k or not np.isfinite(s).all(): raise ValueError('Invalid ridge statistics')
    u=np.triu_indices(k); A=np.zeros((k,k)); A[u]=s[:len(u[0])]; A[(u[1],u[0])]=A[u]; reg=np.eye(k)*alpha; reg[-1,-1]=0; H=A+reg
    if np.linalg.eigvalsh(H).min()<=0: raise ValueError('Non-positive-definite regularized system')
    return np.linalg.solve(H,s[len(u[0]):]),float(np.linalg.cond(H))
