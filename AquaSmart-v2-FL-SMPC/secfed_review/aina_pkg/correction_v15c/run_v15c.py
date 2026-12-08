"""Frozen V15A state-space V2 replay with isolated authenticated V14 sums."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,pickle,platform,sys,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from ss_math import plain,PHASES
from ss_eval import evaluate
from ss_lab import run_lab
HERE=Path(__file__).resolve().parent; REF=HERE/'reference'; TOL=1e-7
KEYS={'rmse':['target','seed','nlab','delta','month','method'],'monitor':['variant','target','seed','nlab','delta','month'],'cover':['variant','target','seed','nlab','delta','month']}
VALUES={'rmse':['rmse'],'monitor':['z','alarm'],'cover':['cover','width']}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,o):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(o,indent=2,allow_nan=False)+'\n'); tmp.replace(p)
def plan(full):
    sites=sorted(pd.read_csv(REF/'cache_coverage.csv').site.unique()); assert len(sites)==15
    files=[p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.json','.txt') and '__pycache__' not in p.parts]
    return dict(protocol='secfed-v15c-state-space-v2-fixed-roster-2',full=full,source_sha256={p.relative_to(HERE).as_posix():sha(p) for p in sorted(files)},targets=sites if full else sites[:2],seeds=list(range(5)) if full else [0],phases=[list(x) for x in PHASES],scale=10**12,tolerance=TOL,policy='Exact V15A ss_twin_v2 no privacy noise, 2016 donor cache all rows, 2017 target cache, original label sampling and clipping; public counts; one release per target reused across seeds; fixed roster; trusted preparer/host and passive coordinator; no DP claim or monitor tuning.')
def load_cache(path):
    good,data=pickle.load(path.open('rb')); cov=pd.read_csv(REF/'cache_coverage.csv'); sites=sorted(cov.site.unique())
    if list(good)!=sites or len(cov)!=360 or cov.duplicated(['site','month']).any(): raise ValueError('Cache sites mismatch')
    for row in cov.itertuples():
        a=data[row.site,int(row.month)-1]
        if a.shape!=(row.rows,8) or not np.isfinite(a).all() or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=row.array_sha256: raise ValueError(f'Cache mismatch: {row.site} month {row.month}')
    return good,data
def pack(data,s,months): return np.vstack([np.c_[data[s,m],np.full(len(data[s,m]),m)] for m in months])
def compare_frames(a,b,kind):
    x=pd.DataFrame(a); y=pd.DataFrame(b); keys=KEYS[kind]; vals=VALUES[kind]
    if x.duplicated(keys).any() or y.duplicated(keys).any(): raise ValueError('Duplicate comparison key '+kind)
    x=x.set_index(keys).sort_index(); y=y.set_index(keys).sort_index()
    if not x.index.equals(y.index): raise ValueError('Mismatched comparison keys '+kind)
    diffs={v:float(np.max(np.abs(x[v].to_numpy(float)-y[v].to_numpy(float)))) for v in vals}
    return dict(rows=len(x),max_difference=diffs,equivalent=all(v<=TOL for v in diffs.values()))
def compare(p,s,ref):
    diffs={k:float(np.max(np.abs(np.asarray(p[k])-np.asarray(s[k])))) for k in ('mean','sd','model','noise','nu0','prior_diag','drift_diag')}
    c={k:compare_frames(p['target_scores'][k],s['target_scores'][k],k) for k in KEYS}; r={k:compare_frames(p['target_scores'][k],ref[k],k) for k in KEYS}
    return dict(parameter_differences=diffs,secure_vs_plain=c,plain_vs_v15a=r,equivalence=all(v<=TOL for v in diffs.values()) and all(v['equivalent'] for v in [*c.values(),*r.values()]))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['freeze','run'],required=True); ap.add_argument('--full',action='store_true'); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--cache',type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15c_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise SystemExit('Existing plan: choose new output directory')
        write(pp,plan(a.full)); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not a.cache or not a.plan_sha256 or not pp.is_file(): ap.error('run requires frozen plan, --cache and --plan-sha256')
    p=json.loads(pp.read_text());
    if sha(pp)!=a.plan_sha256 or p!=plan(p['full']): raise SystemExit('Plan or source mismatch')
    if not shutil.which('bwrap'): raise SystemExit('Bubblewrap required: no non-isolated CLI fallback')
    if (out/'status.json').exists(): raise SystemExit('Existing run: choose new output directory')
    good,data=load_cache(a.cache); print('CACHE VERIFIED: 360 blocks',flush=True)
    import cryptography
    write(out/'environment.json',dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,cryptography=cryptography.__version__,platform=platform.platform(),bwrap=shutil.which('bwrap')))
    refs={k:pd.read_csv(REF/f'ss2_{k}.csv') for k in KEYS}; cp=out/'checkpoints'; cp.mkdir(); summary=[]; transcripts=[]; collected={k:[] for k in KEYS}
    try:
        for t in p['targets']:
            rows={s:pack(data,s,range(12)) for s in good if s!=t}; test=pack(data,t,range(12,24)); public=dict(target=t,target_index=good.index(t),seeds=p['seeds'],counts={k:len(v) for k,v in rows.items()},config={'rounds':5,'alpha':.1},dimension=7)
            expected=plain(rows); expected['target_scores']=evaluate(test,expected,public); s=run_lab(public,rows,np.empty((0,9)),{'all':test},a.timeout,isolated=True); ref={k:v[(v.target==t)&v.seed.isin(p['seeds'])] for k,v in refs.items()}; c=compare(expected,s,ref); rounds=s['rounds']; tr=[r['transcript_sha256'] for r in rounds]
            if [(r['phase'],r['dimension']) for r in rounds]!=list(PHASES) or len(set(tr))!=5 or any(r['n_masked_uploads']!=14 for r in rounds) or s['tls_versions']!=['TLSv1.3'] or not s['isolated'] or not s.get('namespace_verification',{}).get('all_actors_live') or s['namespace_verification']['actors']!=16: raise ValueError('Protocol evidence mismatch')
            transcripts.extend(tr); record=dict(target=t,plan_sha256=a.plan_sha256,public=public,plain=expected,secure=s,comparison=c); write(cp/f'{t}.json',record)
            row=dict(target=t,equivalence=c['equivalence'],max_parameter_difference=max(c['parameter_differences'].values()),max_rmse_difference=c['secure_vs_plain']['rmse']['max_difference']['rmse'],max_reference_difference=c['plain_vs_v15a']['rmse']['max_difference']['rmse'],operations=len(rounds),masked_contributions=sum(x['n_masked_uploads'] for x in rounds),frame_bytes=sum(x['frame_bytes'] for x in rounds),secure_wall_sec=s['secure_wall_sec'],provision_wall_sec=s['provision_wall_sec']); summary.append(row); pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
            for k in KEYS: collected[k].extend(s['target_scores'][k])
            print(t,'equivalence=',c['equivalence'],'RMSE delta=',row['max_rmse_difference'],'reference delta=',row['max_reference_difference'],flush=True)
            if not c['equivalence']: raise ValueError('Numerical comparison failed; checkpoint retained')
        assert len(set(transcripts))==len(transcripts)
        for k,rows in collected.items(): pd.DataFrame(rows).to_csv(out/f'secure_{k}.csv',index=False)
        df=pd.DataFrame(collected['rmse']); m=pd.DataFrame(collected['monitor']); cv=pd.DataFrame(collected['cover']); table=df.groupby(['delta','nlab','method']).rmse.mean().unstack('method'); table.to_csv(out/'rmse_means.csv'); fa=m[(m.variant=='KF-site')&(m.delta==0)].groupby(['target','seed','nlab']).alarm.any(); coverage=cv[(cv.variant=='KF-site')&(cv.delta==0)].groupby('target').cover.mean(); base=[k for k in table if not k.startswith('KF')]; metrics=dict(pooled_false_alarm=float(fa.mean()),max_site_false_alarm=float(fa.groupby('target').mean().max()),coverage_mean=float(coverage.mean()),coverage_min=float(coverage.min()),coverage_max=float(coverage.max()),gain_vs_best_baseline=[dict(delta=float(i[0]),nlab=int(i[1]),gain=float(1-r['KF-site']/r[base].min())) for i,r in table.iterrows()]); write(out/'metrics.json',metrics)
        write(out/'status.json',dict(status='complete',targets=len(summary),operations=len(transcripts),masked_contributions=sum(x['masked_contributions'] for x in summary),all_equivalent=True,frame_bytes=sum(x['frame_bytes'] for x in summary),rows={k:len(v) for k,v in collected.items()}))
    except Exception as e:
        write(out/'status.json',dict(status='failed',completed=len(summary),error=str(e))); raise
    print('SAVED',out,flush=True)
if __name__=='__main__': main()
