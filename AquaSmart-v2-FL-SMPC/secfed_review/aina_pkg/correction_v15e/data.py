"""Original V15A eligibility without the two random sampling stages."""
import hashlib,json,pickle
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
W=['airTemperature','dewTemperature','windSpeed']
SITES=json.loads((HERE/'manifest.json').read_text())['audit']['eligible_for_training']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def verify_raw(root):
    out={}
    for k,v in json.loads((HERE/'manifest.json').read_text())['audit']['data'].items():
        p=root/(k+'.csv'); out[k]={'sha256':sha(p),'bytes':p.stat().st_size}
        if out[k]!=v: raise ValueError('Raw dataset mismatch: '+k)
    return out

def prepare(root,work,sites=SITES):
    work.mkdir(parents=True,exist_ok=False)
    md=pd.read_csv(root/'metadata.csv'); md['sqm']=pd.to_numeric(md.sqm,errors='coerce'); hdr=pd.read_csv(root/'electricity.csv',nrows=0).columns
    md=md[md.building_id.isin(hdr)&np.isfinite(md.sqm)&(md.sqm>0)].copy(); md['site_id']=md.site_id.astype(str)
    if md.building_id.duplicated().any(): raise ValueError('Duplicate building metadata')
    groups={s:md[md.site_id==s] for s in sites}; wx=pd.read_csv(root/'weather.csv',usecols=['timestamp','site_id']+W); wx.timestamp=pd.to_datetime(wx.timestamp); wx.site_id=wx.site_id.astype(str); wx=wx.set_index(['site_id','timestamp'])[W]
    if not wx.index.is_unique: raise ValueError('Duplicate weather timestamp')
    counts={(s,m):0 for s in sites for m in range(24)}; audit={s:dict(cells=0,nonpositive_or_nonfinite=0,weather_missing_positive=0,retained=0) for s in sites}; last=None
    for i,chunk in enumerate(pd.read_csv(root/'electricity.csv',usecols=['timestamp']+list(md.building_id),chunksize=168)):
        t=pd.to_datetime(chunk.timestamp); mask=t.dt.year.between(2016,2017); chunk=chunk.loc[mask]; t=t.loc[mask]
        if not len(t): continue
        if not t.is_monotonic_increasing or t.duplicated().any() or (last is not None and t.iloc[0]<=last): raise ValueError('Electricity timestamp order or duplicates')
        last=t.iloc[-1]; h=t.dt.hour.to_numpy(); sin=np.sin(2*np.pi*h/24); cos=np.cos(2*np.pi*h/24); wk=(t.dt.day_of_week.to_numpy()>=5).astype(float); mon=(t.dt.year.to_numpy()-2016)*12+t.dt.month.to_numpy()-1
        for s,g in groups.items():
            vals=chunk[list(g.building_id)].apply(pd.to_numeric,errors='coerce').to_numpy(float); w=wx.reindex(pd.MultiIndex.from_arrays([[s]*len(t),t])).to_numpy(float)
            pos=np.isfinite(vals)&(vals>0); valid=pos&np.isfinite(w).all(1)[:,None]; a=audit[s]; a['cells']+=int(vals.size); a['nonpositive_or_nonfinite']+=int(vals.size-pos.sum()); a['weather_missing_positive']+=int(pos.sum()-valid.sum()); a['retained']+=int(valid.sum())
            ii,jj=np.nonzero(valid); rows=np.column_stack((w[ii],sin[ii],cos[ii],wk[ii],np.log(g.sqm.to_numpy(float))[jj],np.log1p(vals[ii,jj])))
            for m in np.unique(mon[ii]):
                b=np.asarray(rows[mon[ii]==m],dtype='<f8');
                with (work/f'{s}_{m:02d}.bin').open('ab') as f: b.tofile(f)
                counts[s,int(m)]+=len(b)
        if i%20==0: print('RAW chunks',i+1,'retained',sum(counts.values()),flush=True)
    if min(counts.values())<100: raise ValueError('Missing or insufficient site-month')
    for a in audit.values(): assert a['cells']==a['retained']+a['nonpositive_or_nonfinite']+a['weather_missing_positive']
    cov=[dict(site=s,month=m+1,rows=n,array_sha256=sha(work/f'{s}_{m:02d}.bin')) for (s,m),n in counts.items()]
    return cov,audit

def load_full(work,cov):
    data={}
    for r in cov:
        s,m,n=r['site'],int(r['month'])-1,int(r['rows']); p=work/f'{s}_{m:02d}.bin'
        if p.stat().st_size!=n*64 or sha(p)!=r['array_sha256']: raise ValueError('Full cache mismatch '+str(p))
        data[s,m]=np.memmap(p,dtype='<f8',mode='r',shape=(n,8))
    if set(data)!={(s,m) for s in SITES for m in range(24)}: raise ValueError('Incomplete full cache')
    return data

def load_sample(path):
    # Trusted local cache created by V15A only. Pickle is not safe for untrusted input.
    good,data=pickle.load(open(path,'rb')); cov=pd.read_csv(HERE/'sample_coverage.csv')
    if list(good)!=SITES or len(cov)!=360: raise ValueError('Sample roster mismatch')
    for r in cov.itertuples():
        a=data[r.site,int(r.month)-1]
        if a.shape!=(r.rows,8) or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=r.array_sha256: raise ValueError('Sample mismatch')
    return data,cov
