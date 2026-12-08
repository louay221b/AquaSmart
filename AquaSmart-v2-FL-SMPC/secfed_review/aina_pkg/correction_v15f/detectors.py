"""Fixed, causal detectors. No selection or fitting on the monitoring horizon."""
import numpy as np
CAL=5
METHODS=('Original full horizon','Original matched','Local robust','CUSUM','EWMA','Energy EWMA')
def robust(x,floor):
    x=np.asarray(x,float); med=float(np.median(x)); return med,max(float(1.4826*np.median(np.abs(x-med))),floor)
def scores(z,energy,nlab):
    z=np.asarray(z,float); energy=np.asarray(energy,float)
    if len(z)!=len(energy) or len(z)<=CAL or not np.isfinite(z).all() or not np.isfinite(energy).all() or np.any(energy<=0): raise ValueError('Invalid innovations')
    center,scale=robust(z[:CAL],1.); loge=np.log(energy); ec,es=robust(loge[:CAL],max(.15,np.sqrt(2/nlab)))
    out=[]; pos=neg=ew=ev=0.; lam=.3
    for j in range(len(z)):
        original=abs(z[j]); row={'Original full horizon':(original,original>3,True)}
        if j<CAL:
            row.update({m:(0.,False,False) for m in METHODS[1:]})
        else:
            u=(z[j]-center)/scale; v=(loge[j]-ec)/es
            pos=max(0.,pos+u-.5); neg=max(0.,neg-u-.5); ew=(1-lam)*ew+lam*u; ev=(1-lam)*ev+lam*v
            sd=np.sqrt(lam/(2-lam)*(1-(1-lam)**(2*(j-CAL+1))))
            a=abs(u); b=max(pos,neg); c=abs(ew)/sd; d=ev/sd
            row.update({'Original matched':(original,original>3,True),'Local robust':(a,a>3,True),'CUSUM':(b,b>5,True),'EWMA':(c,c>3,True),'Energy EWMA':(d,d>3,True)})
        out.append(row)
    return out,dict(center=center,scale=scale,energy_center=ec,energy_scale=es)

def innovation(Z,y,th,P,sk):
    """Predictive covariance C=sk I+Z P Z^T. Woodbury quadratic form."""
    e=y-Z@th; zb=Z.mean(0); z=float(e.mean()/np.sqrt(zb@P@zb+sk/len(y)))
    Pi=np.linalg.inv(P); Pn=np.linalg.inv(Pi+Z.T@Z/sk); w=Z.T@e/sk
    energy=float((e@e/sk-w@Pn@w)/len(y))
    if energy<=0 or not np.isfinite(energy): raise ValueError('Nonpositive innovation energy')
    return z,energy,Pn,Pi,e

def replay(a,months,hp,seed,nlab,ti,scenario):
    mu,sd=np.array(hp['mean']),np.array(hp['sd']); thT=np.array(hp['model']); th=thT.copy(); P=np.diag(hp['prior_diag']); Q=np.diag(hp['drift_diag']); s2=hp['noise']; nu0=hp['nu0']; S=nu0*s2; ns=0
    rg=np.random.default_rng(1000*seed+10*ti+nlab); zs=[]; energies=[]
    for j,m in enumerate(months):
        l=a[m][rg.choice(len(a[m]),nlab,replace=False)]; Z=np.c_[(l[:,:7]-mu)/sd,np.ones(nlab)]; f=1.; off=np.zeros(8)
        if j>=CAL:
            if scenario.startswith('abrupt'): off[-1]=float(scenario.split('_')[1])
            elif scenario=='ramp_1': off[-1]=min(1.,(j-4)/4)
            elif scenario=='recurrent_1': off[-1]=float((j-5)%4<2)
            elif scenario=='variance_1.5': f=1.5; off=(1-f)*thT
        y=f*l[:,7]+Z@off; sk=max(S/(nu0+ns),.1*s2); z,en,Pn,Pi,e=innovation(Z,y,th,P,sk); zs.append(z); energies.append(en)
        hq=np.einsum('ij,jk,ik->i',Z,P,Z); th=Pn@(Pi@th+Z.T@y/sk); P=Pn+Q; S+=float(np.sum(e**2-hq)); ns+=nlab
    return np.array(zs),np.array(energies)
