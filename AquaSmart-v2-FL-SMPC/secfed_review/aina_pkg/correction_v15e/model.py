"""Full-row exact moment evaluation, with V15C state-space math retained."""
import numpy as np
from reference_ss_math import ALPHA,R,design,model,noise,decode_noise,r2,result,IU
P=8; E=np.eye(P); GRID=(.001,.01,.1,1.,10.); CHUNK=50000

def chunks(a):
    for i in range(0,len(a),CHUNK): yield a[i:i+CHUNK]
def raw(a):
    H=np.zeros((9,9))
    for b in chunks(a):
        u=np.c_[b[:,:7],np.ones(len(b)),b[:,7]]; H+=u.T@u
    return H

def standardized(H,mu,sd):
    T=np.eye(9); T[:7,:7]=np.diag(1/sd); T[7,:7]=-mu/sd
    return T.T@H@T

def get_stats(H): return H[:8,:8],H[:8,8],H[8,8],int(round(H[7,7]))
def sse(H,w):
    A,b,c,n=get_stats(H); return max(float(w@A@w-2*w@b+c),0.)
def rmse(H,w): return np.sqrt(sse(H,w)/H[7,7])
def solve(H,alpha=ALPHA,lam=0.,prior=None):
    A,b,c,n=get_stats(H); return np.linalg.solve(A/n+alpha*R+lam*E,b/n+lam*(np.zeros(P) if prior is None else prior))
def scaler(H):
    n=H[7,7]; mu=H[:7,7]/n; var=np.diag(H)[:7]/n-mu**2
    if np.any(var<=0): raise ValueError('Zero feature variance')
    return mu,np.sqrt(var)
def release(data,raws,donors,months):
    # Scaler and site summaries use all eligible donor observations only.
    dh={s:sum(raws[s,m] for m in months) for s in donors}; pool=sum(dh.values()); mu,sd=scaler(pool); N=pool[7,7]; K=len(donors); loc=[]; reg=[]
    for s in donors:
        st=[]
        for m in months:
            H=standardized(raws[s,m],mu,sd); A,b,c,n=get_stats(H); inv=np.linalg.inv(A+n*ALPHA*R); th=inv@b; Ac=np.zeros((8,8)); bc=np.zeros(8)
            for a in chunks(data[s,m]):
                Z=design(a,mu,sd); Zc=Z*np.minimum(1,6/np.linalg.norm(Z,axis=1))[:,None]; yc=np.clip(a[:,7]-5,-5,5); Ac+=Zc.T@Zc; bc+=Zc.T@yc
            st.append(dict(n=n,th=th,S=inv@A@inv,rss=sse(H,th),dof=n-8,Ac=Ac,bc=bc))
        loc.append(st); reg.append(standardized(dh[s],mu,sd))
    a=sum(np.r_[sum(v['Ac'] for v in st)[IU],sum(v['bc'] for v in st)]/N for st in loc); b=sum(noise(st,K) for st in loc); c=sum(r2(st,model(a),decode_noise(b)[0],K) for st in loc); hp=result(mu,sd,a,b,c)
    # Static EB V15A estimator, on the same full donor rows, no clipping.
    H=sum(reg); ridge=solve(H); n=[get_stats(h)[3] for h in reg]; th=[solve(h) for h in reg]; th0=sum(ni*w for ni,w in zip(n,th))/sum(n); var=[]; M=[]
    for h,w in zip(reg,th):
        A,_,_,ni=get_stats(h); iv=np.linalg.inv(A+ni*ALPHA*R); v=sse(h,w)/(ni-8); var.append(v); d=w-th0; M.append(np.outer(d,d)-v*iv@A@iv)
    M=np.mean(M,axis=0); ew,ev=np.linalg.eigh((M+M.T)/2); covs={'EB-diag':np.diag(np.maximum(np.diag(M),1e-8)),'EB-full':(ev*np.maximum(ew,1e-8))@ev.T,'EB-iso':max(np.trace(M)/8,1e-8)*E}
    # Deterministic full-batch FedAvg baseline, same pooled ridge objective.
    # Not the archived minibatch FedAvg of V14.
    hs=[get_stats(h) for h in reg]; lr=.5/max(np.linalg.eigvalsh(A/ni+ALPHA*R).max() for A,b,c,ni in hs); w=np.zeros(8)
    for _ in range(40):
        updates=[]
        for A,b,c,ni in hs:
            z=w.copy()
            for _ in range(3): z-=lr*((A/ni+ALPHA*R)@z-b/ni)
            updates.append(ni*z)
        w=sum(updates)/sum(n)
    return hp,dict(ridge=ridge,fedavg=w,covs=covs,noise=float(np.mean(var)),fedavg_lr=float(lr),fedavg_donor_objective=float(sse(H,w)/N+ALPHA*w@R@w),ridge_donor_objective=float(sse(H,ridge)/N+ALPHA*ridge@R@ridge))

def labels_stats(Z,y):
    u=np.c_[Z,y]; return u.T@u

def tuned(Z,y,prior=None):
    # Analytic leave-one-out for normalized loss; use n-1 penalty exactly.
    n=len(y)
    if n<5: return solve(labels_stats(Z,y),.1,1. if prior is not None else 0.,prior)
    H=labels_stats(Z,y); A,b,_,_=get_stats(H); best=None
    for val in GRID:
        alpha=.1 if prior is not None else val; lam=val if prior is not None else 0.; mat=alpha*R+lam*E; inv=np.linalg.inv(A+(n-1)*mat+1e-10*E); v=np.zeros(8) if prior is None else lam*prior; w=inv@(b+(n-1)*v); hat=np.einsum('ij,jk,ik->i',Z,inv,Z); loss=np.mean(((y-Z@w)/np.maximum(1-hat,1e-12))**2)
        if best is None or loss<best[0]: best=(loss,val)
    return solve(H,.1 if prior is not None else best[1],best[1] if prior is not None else 0.,prior)

def cold(data,raws,tgt,train,test,hp,stat,seeds):
    mu,sd=np.array(hp['mean']),np.array(hp['sd']); H=standardized(sum(raws[tgt,m] for m in test),mu,sd); lengths=[len(data[tgt,m]) for m in train]; edges=np.cumsum([0]+lengths); out=[]
    for seed in seeds:
        rg=np.random.default_rng(70000+seed); idx=rg.choice(edges[-1],100,replace=False); a=np.array([data[tgt,train[np.searchsorted(edges,i,side='right')-1]][i-edges[np.searchsorted(edges,i,side='right')-1]] for i in idx]); z=design(a,mu,sd); y=a[:,7]; ridge=stat['ridge']
        for n in (0,5,10,20,50,100):
            ws={'Regional ridge':ridge,'FedAvg full-batch':stat['fedavg']}
            if n:
                Z,Y=z[:n],y[:n]; ls=labels_stats(Z,Y); ws.update({'Local ridge':solve(ls,.1,1e-6),'Local ridge tuned':tuned(Z,Y),'Proximal tuned':tuned(Z,Y,ridge)})
                for k,S in stat['covs'].items():
                    pi=np.linalg.inv(S+1e-9*E); ws[k]=np.linalg.solve(Z.T@Z/stat['noise']+pi,Z.T@Y/stat['noise']+pi@ridge)
            else: ws.update({k:ridge for k in stat['covs']}); ws['Proximal tuned']=ridge
            for k,w in ws.items(): out.append(dict(target=tgt,seed=seed,n=n,method=k,rmse=float(rmse(H,w)),test_rows=int(H[7,7])))
    return out

SCENARIOS=('none','abrupt_0.3','abrupt_1','ramp_1','recurrent_1','variance_1.5')
def shift(s,j,th):
    # y' = factor*y + Z@offset; variance stress scales residual to fixed prior.
    off=np.zeros(8); factor=1.
    if j>=5:
        if s.startswith('abrupt'): off[-1]=float(s.split('_')[1])
        elif s=='ramp_1': off[-1]=min(1.,(j-4)/4)
        elif s=='recurrent_1': off[-1]=float((j-5)%4<2)
        elif s=='variance_1.5': factor=1.5; off=(1-factor)*th
    return factor,off

def transformed(H,f,off):
    T=np.eye(9); T[:8,8]=off; T[8,8]=f; return T.T@H@T

def dynamic(data,raws,tgt,months,hp,seeds,ti,scenarios=SCENARIOS,extra=True,calibration=True):
    mu,sd=np.array(hp['mean']),np.array(hp['sd']); thT=np.array(hp['model']); Sig=np.diag(hp['prior_diag']); Q=np.diag(hp['drift_diag']); s2=hp['noise']; nu0=hp['nu0']; out=[]; mon=[]; cov=[]
    # Batch trajectories month by month: full data read once per month for KF coverage/MAE.
    trajectories=[]
    for seed in seeds:
        for nl in (20,100):
            rg=np.random.default_rng(1000*seed+10*ti+nl); ids={m:rg.choice(len(data[tgt,m]),nl,replace=False) for m in months}
            for sc in scenarios:
                variants={'KF-site':(1,True),'KF-global':(1,False),'KF-site, Q=0':(0,True)}
                state={k:[thT.copy(),Sig.copy(),nu0*s2,0] for k in variants}; trajectories.append((seed,nl,sc,ids,variants,state,[],[]))
    for j,m in enumerate(months):
        a=data[tgt,m]; H=standardized(raws[tgt,m],mu,sd); toscore=[]
        for seed,nl,sc,ids,variants,state,hZ,hy in trajectories:
            f,off=shift(sc,j,thT); Hs=transformed(H,f,off); l=a[ids[m]]; Zl=design(l,mu,sd); yl=f*l[:,7]+Zl@off; preds={'Stale regional':thT}
            for W,nm in [(1,'Local ridge, last month'),(3,'Local ridge, last 3 months'),(99,'Local ridge, all labels')]:
                preds[nm]=solve(labels_stats(np.vstack(hZ[-W:]),np.concatenate(hy[-W:]))) if hZ else thT
            for W,nm in [(3,'Proximal lam=1, last 3 months'),(99,'Proximal lam=1, all labels')]:
                preds[nm]=solve(labels_stats(np.vstack(hZ[-W:]),np.concatenate(hy[-W:])),.1,1.,thT) if hZ else thT
            if extra:
                for W in (3,99):
                    preds[f'Local tuned W{W}']=tuned(np.vstack(hZ[-W:]),np.concatenate(hy[-W:])) if hZ else thT
                    preds[f'Proximal tuned W{W}']=tuned(np.vstack(hZ[-W:]),np.concatenate(hy[-W:]),thT) if hZ else thT
            key=dict(target=tgt,seed=seed,nlab=nl,scenario=sc,month=m+1)
            for k,(qs,site) in variants.items():
                th,Pm,S,ns=state[k]; sk=max(S/(nu0+ns),.1*s2) if site else s2; preds[k]=th
                if k in ('KF-site','KF-global'):
                    zb=Zl.mean(0); z=float(np.mean(yl-Zl@th)/np.sqrt(zb@Pm@zb+sk/nl)); mon.append(dict(**key,variant=k,z=z,alarm=abs(z)>3.))
                    if calibration: toscore.append((key,k,th,Pm,sk,f,off))
                e=yl-Zl@th; hq=np.einsum('ij,jk,ik->i',Zl,Pm,Zl); Pi=np.linalg.inv(Pm); Pn=np.linalg.inv(Pi+Zl.T@Zl/sk); thn=Pn@(Pi@th+Zl.T@yl/sk); state[k]=[thn,Pn+qs*Q,S+float(np.sum(e**2-hq)),ns+nl]
            for k,w in preds.items(): out.append(dict(**key,method=k,rmse=float(rmse(Hs,w)),test_rows=len(a)))
            hZ.append(Zl); hy.append(yl)
        if toscore:
            # Batched exact row scoring: reuse quadratic features across all trajectories.
            # Upper-triangle products avoid materializing row-wise 8x8 matrices.
            ii,jj=IU; weights=np.where(ii==jj,1.,2.); W=np.column_stack([off-th for _,_,th,_,_,_,off in toscore]); Pweights=np.column_stack([Pm[IU]*weights for _,_,_,Pm,_,_,_ in toscore]); fvec=np.array([f for _,_,_,_,_,f,_ in toscore]); skvec=np.array([sk for _,_,_,_,sk,_,_ in toscore]); sums=np.zeros((len(toscore),3))
            for b in chunks(a):
                Z=design(b,mu,sd); yy=b[:,7]; products=Z[:,ii]*Z[:,jj]
                for start in range(0,len(toscore),16):
                    sl=slice(start,start+16); err=np.abs(yy[:,None]*fvec[sl]+Z@W[:,sl]); sdv=np.sqrt(products@Pweights[:,sl]+skvec[sl]); sums[sl,0]+=np.count_nonzero(err<=1.6449*sdv,axis=0); sums[sl,1]+=err.sum(axis=0); sums[sl,2]+=(2*1.6449*sdv).sum(axis=0)
            for (key,k,*_),v in zip(toscore,sums/len(a)): cov.append(dict(**key,variant=k,cover=float(v[0]),mae=float(v[1]),width=float(v[2])))
    return out,mon,cov
