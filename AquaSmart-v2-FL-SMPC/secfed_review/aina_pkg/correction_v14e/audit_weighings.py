"""V14E: audit candidate weighing dates; no model fitting or interpolation."""
from pathlib import Path
import argparse, hashlib, json, re, itertools
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
MANIFEST=HERE/'v5_intervals_manifest.json'
ANCHOR=pd.Timestamp('2021-06-19')
GRID=pd.date_range(ANCHOR,periods=17,freq='14D')
FEATURES={'temperature':('temperature','temp'),'dissolved_oxygen':('dissolved oxygen','disolved oxygen','dissolved_oxygen'),'ph':('ph',),'turbidity':('turbidity',),'ammonia':('ammonia',),'nitrate':('nitrate',)}
FOLDS=[('2021-07-10','2021-07-20','2021-08-10'),('2021-07-20','2021-08-10',None)]

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def plan():
    m=json.loads(MANIFEST.read_text())
    return dict(protocol='secfed-v14e-weighing-audit-2',sites=sorted(m['audit']['eligible']),raw_sha256={s:x['sha256'] for s,x in m['data'].items()},source_sha256={p.name:sha(p) for p in [Path(__file__),MANIFEST]},grid=[str(x.date()) for x in GRID],features=list(FEATURES),folds=FOLDS,window_days=14,day_min_hours=12,coverage_days=[1,3,7,14],primary_min_days=3,interpolation_tolerance_g=.015,rules=['Candidate dates inferred from published fortnightly grid, not verified physical records. No missing dates reconstructed.','Use raw fish-only and timestamped rows for labels. Unique mode of positive weight below 2000 g; ties excluded, conflicting values flagged; length is diagnostic only.','Prefer the exact created_at timestamp column when present (including when Date also exists); otherwise require a unique historical timestamp alias. No cross-column filling. Keep recorded wall date, do not convert to UTC. Date-only rows may supply labels but not sensor hours.','Sensor features use only 14 calendar days strictly before candidate date; each feature-day requires 12 distinct hours. No interpolation. Historical V5 sensor range/clipping rules; no labels used to compute features.','Primary exploratory coverage: at least three observed days for each of six features; also report 1,7,14-day thresholds. No performance-based eligibility.','Compare exact-time sensor means between pairs of ponds as a diagnostic of shared streams, not a proof of site independence.','No models fitted. No new measurements or labels generated.'])
def parse_time(series):
    s=series.astype('string').str.strip().str.replace(r'\s+(?:CEST|CET|UTC|GMT)$','',regex=True,case=False)
    has_clock=s.str.contains(r'\d{1,2}:\d{2}',regex=True,na=False)
    s.loc[has_clock]=s.loc[has_clock].str.replace(r'(?<=\d)[+-]\d{2}:?\d{2}$','',regex=True).str.replace(r'Z$','',regex=True).str.strip()
    t=pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]')
    for fmt in ('%Y-%m-%d %H:%M:%S.%f','%Y-%m-%d %H:%M:%S','%Y-%m-%d %H:%M','%Y-%m-%dT%H:%M:%S.%f','%Y-%m-%dT%H:%M:%S','%Y-%m-%dT%H:%M','%Y-%m-%d','%d/%m/%Y %H:%M:%S','%d/%m/%Y %H:%M','%d/%m/%Y','%d-%m-%Y %H:%M:%S','%d-%m-%Y'):
        missing=t.isna()
        if missing.any(): t.loc[missing]=pd.to_datetime(s.loc[missing],format=fmt,errors='coerce').astype('datetime64[ns]')
    return t,has_clock

def find_col(cols,aliases,required=True):
    hits=[c for c in cols if any(a in str(c).strip().lower() for a in aliases)]
    if len(hits)>1: raise ValueError(f'Ambiguous columns {hits} for {aliases}')
    if not hits and required: raise ValueError(f'Missing column {aliases}')
    return hits[0] if hits else None

def timestamp_col(cols):
    # The historical V5 loader takes the first timestamp-like field. In the
    # reported dual-column schema created_at is first and is the primary clock.
    primary=[c for c in cols if str(c).strip().lower()=='created_at']
    if len(primary)>1: raise ValueError(f'Ambiguous created_at columns {primary}')
    if primary: return primary[0]
    return find_col(cols,('created','date','time'))

def mode_info(s):
    s=s.dropna(); vc=s.value_counts()
    if not len(vc): return None,0,0,False
    tie=bool((vc==vc.iloc[0]).sum()>1)
    return (None if tie else float(vc.index[0])),int(len(vc)),int(vc.iloc[0]),tie

def numeric(raw,c): return pd.to_numeric(raw[c],errors='coerce').replace([np.inf,-np.inf],np.nan)
def read_pond(raw,site):
    tc=timestamp_col(raw.columns); wc=find_col(raw.columns,('weight',)); lc=find_col(raw.columns,('length',),False)
    t,clock=parse_time(raw[tc]); day=t.dt.normalize(); w=numeric(raw,wc); w=w.where(w.gt(0)&w.lt(2000)); length=numeric(raw,lc) if lc else pd.Series(np.nan,index=raw.index)
    daily=[]
    for d,ix in pd.Series(day.index,index=day.index).groupby(day,sort=True):
        ii=ix.to_numpy(); val,unique,count,tie=mode_info(w.loc[ii]); le,lu,_,lt=mode_info(length.loc[ii]);
        if unique: daily.append(dict(date=d,weight=val,weight_values=unique,modal_rows=count,weight_tie=tie,length=le,length_values=lu,length_tie=lt,rows_with_weight=int(w.loc[ii].notna().sum()),date_only_weight_rows=int((w.loc[ii].notna()&~clock.loc[ii]).sum())))
    events=[]; dmap={r['date']:r for r in daily}
    x=pd.DataFrame({f:numeric(raw,find_col(raw.columns,a)) for f,a in FEATURES.items()}); x['t']=t
    x=x.loc[clock&t.notna()].copy(); x=x.dropna(subset=list(FEATURES)[:5]); x=x[x.temperature.between(5,40)&x.ph.between(3,11)].copy()
    for f,hi in [('ammonia',5),('nitrate',100),('turbidity',500)]: x[f]=x[f].clip(0,hi)
    exact=x.groupby('t')[list(FEATURES)].mean(); hourly=exact.groupby(exact.index.floor('h')).mean()
    byday=hourly.groupby(hourly.index.normalize()); means=byday.mean().where(byday.count()>=12)
    for d in GRID:
        if d not in dmap: continue
        r=dmap[d]; window=means[(means.index>=d-pd.Timedelta(days=14))&(means.index<d)]; counts=window.count(); avg=window.mean()
        e=dict(site=site,date=str(d.date()),grid_index=int((d-ANCHOR).days//14),**{k:v for k,v in r.items() if k!='date'})
        e['weight_at_most_two_decimals']=bool(r['weight'] is not None and abs(r['weight']*100-round(r['weight']*100))<1e-7)
        e['coverage_min_days']=int(counts.min()); e['label_eligible']=r['weight'] is not None and r['weight_values']==1
        for f in FEATURES: e[f+'_days']=int(counts[f]); e[f]=float(avg[f]) if pd.notna(avg[f]) else None
        for threshold in [1,3,7,14]: e[f'eligible_{threshold}days']=bool(e['label_eligible'] and e['grid_index']>0 and counts.min()>=threshold)
        events.append(e)
    # Only use pairs of adjacent observed grid endpoints; do not fill missing days.
    diagnostics=[]
    for r in daily:
        d=r['date']; k=(d-ANCHOR).days
        if k<0 or k%14==0 or r['weight'] is None or r['weight_values']!=1: continue
        lo=ANCHOR+pd.Timedelta(days=(k//14)*14); hi=lo+pd.Timedelta(days=14)
        if lo not in dmap or hi not in dmap or hi>GRID[-1]: continue
        a,b=dmap[lo],dmap[hi]
        if any(z['weight'] is None or z['weight_values']!=1 for z in (a,b)): continue
        expected=a['weight']+(b['weight']-a['weight'])*(d-lo).days/14
        err=abs(r['weight']-expected); diagnostics.append(dict(site=site,date=str(d.date()),observed_weight_g=r['weight'],linear_reference_g=expected,absolute_difference_g=err,within_tolerance=bool(err<=.015)))
    report=dict(site=site,raw_rows=len(raw),timestamp_column=tc,weight_column=wc,length_column=lc,unparsed_dates=int(t.isna().sum()),date_only_rows=int((t.notna()&~clock).sum()),daily_weight_dates=len(daily),grid_dates_with_weight=len(events),unambiguous_grid_dates=sum(e['label_eligible'] for e in events),grid_with_conflicts=sum(e['weight_values']>1 for e in events),eligible_primary=sum(e['eligible_3days'] for e in events),interpolation_days_checked=len(diagnostics),interpolation_days_matching=sum(e['within_tolerance'] for e in diagnostics))
    return events,diagnostics,report,exact

def coverage(events,sites):
    out=[]
    for threshold in [1,3,7,14]:
        for i,(inner,outer,end) in enumerate(FOLDS):
            for site in sorted(sites):
                es=[e for e in events if e['site']==site and e[f'eligible_{threshold}days']]; dates=[e['date'] for e in es]
                out.append(dict(threshold_days=threshold,fold=i,site=site,inner_train=sum(d<inner for d in dates),inner_validation=sum(inner<=d<outer for d in dates),outer_train=sum(d<outer for d in dates),outer_test=sum(d>=outer and (end is None or d<end) for d in dates)))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--phase',choices=['freeze','audit'],required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--plan-sha256'); a=ap.parse_args(); out=a.output_dir;out.mkdir(parents=True,exist_ok=True); p=out/'v14e_plan.json'; current=plan()
    if a.phase=='freeze':
        if p.exists(): raise FileExistsError(p)
        dump(p,current); print('FROZEN',p,'SHA256:',sha(p)); return
    if not a.dataset_dir or not a.plan_sha256 or sha(p)!=a.plan_sha256 or json.loads(p.read_text())!=json.loads(json.dumps(current)): raise ValueError('Frozen plan mismatch')
    files={f.stem:f for f in a.dataset_dir.glob('*.csv')}; hashes={s:sha(files[s]) for s in current['raw_sha256'] if s in files}
    if hashes!=current['raw_sha256']: raise ValueError('Raw CSV fingerprints differ from V5; do not substitute data')
    events=[]; diag=[]; reports=[]; streams={}
    for s in current['sites']:
        e,d,r,x=read_pond(pd.read_csv(files[s],low_memory=False),s);events+=e;diag+=d;reports.append(r);streams[s]=x
        print(s,'candidate dates',r['grid_dates_with_weight'],'primary eligible',r['eligible_primary'],flush=True)
    overlap=[]
    for s,t in itertools.combinations(current['sites'],2):
        x,y=streams[s].align(streams[t],join='inner',axis=0)
        for f in FEATURES:
            ok=x[f].notna()&y[f].notna(); n=int(ok.sum()); eq=int((x.loc[ok,f]==y.loc[ok,f]).sum()); overlap.append(dict(site_a=s,site_b=t,feature=f,matched_timestamps=n,exact_equal=eq,fraction_equal=eq/n if n else None))
    cov=coverage(events,current['sites'])
    for name,rows in [('candidate_events',events),('interpolation_diagnostics',diag),('pond_audit',reports),('fold_coverage',cov),('shared_sensor_diagnostics',overlap)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    summary=dict(plan_sha256=sha(p),raw_sha256_verified=True,sites=len(reports),candidate_events=len(events),unambiguous_events=sum(e['label_eligible'] for e in events),grid_conflicts=sum(e['weight_values']>1 for e in events),coverage={str(k):sum(e[f'eligible_{k}days'] for e in events) for k in [1,3,7,14]},interpolation_days_checked=len(diag),interpolation_days_matching=sum(e['within_tolerance'] for e in diag),physical_weighings_independently_verified=False,models_fitted=0,reports=reports)
    dump(out/'v14e_audit.json',summary); print('SAVED',out,'candidate events',len(events),'primary eligible',summary['coverage']['3'],flush=True)
if __name__=='__main__': main()
