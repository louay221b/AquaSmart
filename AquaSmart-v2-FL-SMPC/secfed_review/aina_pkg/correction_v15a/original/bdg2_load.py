"""Exploratory plaintext simulation: site-twin drift and refresh policies on BDG2 (retrospective, synthetic fault injection).
Regional twin = pooled ridge (closed form, equal to the FedAvg limit; no secure aggregation is simulated).
Site twin = proximal local adaptation theta=(H+lam I)^-1(Z'y/n+lam*theta_T). Drift: +DELTA on log target for a random subset of sites from month DRIFT_M."""
import numpy as np, pandas as pd, json, sys
D0='/home/claude/work/bdg2/'
W=['airTemperature','dewTemperature','windSpeed']; ALPHA=0.1; LAM=1.0; DELTA=0.3; DRIFT_M=18; NDRIFT=5; SEEDS=range(5)
PER_TRAIN=250; PER_SCORE=1500; WIN=3; THR=1.25
def ts(x): return pd.to_datetime(x)
md=pd.read_csv(D0+'metadata.csv'); md['sqm']=pd.to_numeric(md.sqm,errors='coerce')
hdr=pd.read_csv(D0+'electricity.csv',nrows=0).columns
md=md[md.building_id.isin(hdr)&np.isfinite(md.sqm)&(md.sqm>0)]
sites=sorted(md.site_id.astype(str).unique()); groups={s:md[md.site_id.astype(str)==s] for s in sites}
wx=pd.read_csv(D0+'weather.csv',usecols=['timestamp','site_id']+W); wx.timestamp=ts(wx.timestamp); wx=wx.set_index(['site_id','timestamp'])[W]
rng=np.random.default_rng(12345); store={}
for chunk in pd.read_csv(D0+'electricity.csv',usecols=['timestamp']+list(md.building_id),chunksize=168):
    t=ts(chunk.timestamp)
    if t.dt.year.iloc[0]>2017: break
    hour=t.dt.hour.to_numpy(); sn=np.sin(2*np.pi*hour/24); cs=np.cos(2*np.pi*hour/24); wk=(t.dt.dayofweek.to_numpy()>=5).astype(float)
    mon=(t.dt.year.to_numpy()-2016)*12+t.dt.month.to_numpy()-1
    for s,g in groups.items():
        vals=chunk[list(g.building_id)].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        w=wx.reindex(pd.MultiIndex.from_arrays([[s]*len(t),t])).to_numpy(float)
        valid=np.isfinite(vals)&(vals>0)&np.isfinite(w).all(axis=1)[:,None]
        ii,jj=np.nonzero(valid)
        if not len(ii): continue
        keep=rng.random(len(ii))<min(1,500/len(ii)); ii,jj=ii[keep],jj[keep]
        rows=np.column_stack((w[ii],sn[ii],cs[ii],wk[ii],np.log(g.sqm.to_numpy(float))[jj],np.log1p(vals[ii,jj])))
        for m in np.unique(mon[ii]): store.setdefault((s,int(m)),[]).append(rows[mon[ii]==m])
data={}
for k,v in store.items():
    a=np.vstack(v); 
    if len(a)>PER_SCORE: a=a[rng.choice(len(a),PER_SCORE,replace=False)]
    data[k]=a
good=[s for s in sites if all((s,m) in data and len(data[(s,m)])>=100 for m in range(24))]
print('sites',len(good),good,flush=True)

import pickle
pickle.dump((good,data),open('bdg2_cache.pkl','wb'))
