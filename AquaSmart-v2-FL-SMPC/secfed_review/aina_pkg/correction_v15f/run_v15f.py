"""V15F retrospective, chronological detector comparison. Local computations only."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,pickle,sys,platform
from pathlib import Path
import numpy as np,pandas as pd
from detectors import CAL,METHODS,scores,replay
HERE=Path(__file__).resolve().parent
MAN=json.loads((HERE/'reference_manifest.json').read_text())
TOL=1e-7
KEY=['mode','fold','target','seed','nlab','scenario']
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def write(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(p)
def verify(root):
    for n,h in MAN.items():
        if sha(root/n)!=h: raise ValueError('V15E reference mismatch: '+n)
    p=json.loads((root/'v15e_plan.json').read_text()); s=json.loads((root/'status.json').read_text())
    if s['status']!='complete' or not s['full'] or s['plan_sha256']!=MAN['v15e_plan.json']: raise ValueError('Invalid V15E reference')
    return p

def plan(full):
    return dict(protocol='secfed-v15f-causal-monitor-v1',full=full,source_sha256={str(f.relative_to(HERE)):sha(f) for f in sorted(HERE.rglob('*')) if f.is_file() and f.suffix in ('.py','.json')},reference_sha256=MAN,calibration_months=5,detectors=list(METHODS),parameters=dict(z_threshold=3,median_mad_scale=1.4826,z_scale_floor=1,cusum_k=.5,cusum_h=5,ewma_lambda=.3,ewma_limit=3,energy_scale_floor='max(0.15,sqrt(2/nlab))'),criteria=dict(pooled_nominal_alarm_max=.10,site_nominal_alarm_max=.50,strong_detection_noninferiority_margin=.05),tolerance=TOL,scope='Retrospective fixed-parameter exploratory evaluation on previously inspected V15E data; first five months local calibration, no final-horizon fitting, no independent external test. No-injection is a nominal proxy, not verified absence of real drift. Energy uses whitened label innovation second moment, not a pure variance test. Original full horizon and matched horizon reported separately. No new SMPC operation. No tuning or automatic winner selection.')

def load_caches(root,work,sample,sites):
    fc=pd.read_csv(root/'full_coverage.csv'); sc=pd.read_csv(root/'sample_coverage.csv'); full={}; sampled={}
    if len(fc)!=360 or len(sc)!=360: raise ValueError('Coverage count')
    for r in fc.itertuples():
        if r.site not in sites: continue
        m=int(r.month)-1; p=work/f'{r.site}_{m:02d}.bin'
        if p.stat().st_size!=int(r.rows)*64 or sha(p)!=r.array_sha256: raise ValueError('Full cache hash mismatch '+str(p))
        full[r.site,m]=np.memmap(p,dtype='<f8',mode='r',shape=(int(r.rows),8))
    # Trusted V15A local pickle only, never unpickle an unknown download.
    good,data=pickle.load(open(sample,'rb'))
    for r in sc.itertuples():
        if r.site not in sites: continue
        a=data[r.site,int(r.month)-1]
        if a.shape!=(int(r.rows),8) or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()!=r.array_sha256: raise ValueError('Sample cache mismatch')
        sampled[r.site,int(r.month)-1]=a
    expected={(s,m) for s in sites for m in range(24)}
    if set(full)!=expected or set(sampled)!=expected: raise ValueError('Incomplete cache')
    return {'full':full,'sample':sampled}

def summarize(runs):
    groups=['mode','fold','nlab','scenario','detector']; rows=[]
    for k,g in runs.groupby(groups,sort=True):
        det=g.post_alarm; active=g.active_alarm; delay=g.loc[g.post_alarm,'delay']; site=g.groupby('target').post_alarm.mean(); rows.append(dict(**dict(zip(groups,k)),runs=len(g),sites=len(site),post_alarm_rate=float(det.mean()),active_alarm_rate=float(active.mean()),mean_delay_detected=float(delay.mean()) if len(delay) else None,mean_censored_delay=float(g.censored_delay.mean()),max_site_post_alarm=float(site.max()),full_horizon_alarm_rate=float(g.any_alarm.mean())))
    summary=pd.DataFrame(rows); criteria=[]
    for k,g in summary.groupby(['mode','fold','nlab']):
        n=g[g.scenario=='none'].set_index('detector'); s=g[g.scenario=='abrupt_1'].set_index('detector'); base=float(s.loc['Original matched','post_alarm_rate'])
        for method in METHODS:
            a=n.loc[method]; b=s.loc[method]; criteria.append(dict(mode=k[0],fold=k[1],nlab=k[2],detector=method,nominal_alarm=float(a.post_alarm_rate),max_site=float(a.max_site_post_alarm),strong_detection=float(b.post_alarm_rate),matched_baseline_detection=base,pooled_pass=bool(a.post_alarm_rate<=.1),site_pass=bool(a.max_site_post_alarm<=.5),strong_pass=bool(b.post_alarm_rate>=base-.05),all_pass=bool(a.post_alarm_rate<=.1 and a.max_site_post_alarm<=.5 and b.post_alarm_rate>=base-.05)))
    return summary,pd.DataFrame(criteria)

def paired(runs):
    rows=[]; rng=np.random.default_rng(20261128)
    site=runs.groupby(['mode','fold','nlab','scenario','detector','target']).post_alarm.mean().reset_index()
    for k,g in site.groupby(['mode','fold','nlab','scenario']):
        w=g.pivot(index='target',columns='detector',values='post_alarm'); n=len(w)
        for method in METHODS[2:]:
            d=(w[method]-w['Original matched']).to_numpy(); bs=d[rng.integers(0,n,(5000,n))].mean(1); lo,hi=np.quantile(bs,[.025,.975]); rows.append(dict(mode=k[0],fold=k[1],nlab=k[2],scenario=k[3],detector=method,sites=n,delta_alarm_rate=float(d.mean()),ci_low=float(lo),ci_high=float(hi)))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['freeze','run'],required=True); ap.add_argument('--full',action='store_true'); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--v15e-dir',type=Path); ap.add_argument('--work-dir',type=Path); ap.add_argument('--sample-cache',type=Path); ap.add_argument('--plan-sha256'); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15f_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise ValueError('Choose fresh output dir')
        write(pp,plan(a.full)); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not all((a.v15e_dir,a.work_dir,a.sample_cache,a.plan_sha256)): ap.error('run requires reference, work dir, sample cache, plan hash')
    p=json.loads(pp.read_text());
    if sha(pp)!=a.plan_sha256 or p!=plan(p['full']): raise ValueError('Frozen plan mismatch')
    if (out/'status.json').exists(): raise ValueError('Choose fresh output dir')
    ref=verify(a.v15e_dir); sites=ref['targets'] if p['full'] else ref['targets'][:2]; seeds=ref['seeds'] if p['full'] else [0]; caches=load_caches(a.v15e_dir,a.work_dir,a.sample_cache,sites); print('CACHE VERIFIED',len(sites)*24,'blocks per mode',flush=True)
    hp={(r['mode'],r['fold'],r['target']):r['hp'] for r in json.loads((a.v15e_dir/'commissioning.json').read_text())}; df=pd.read_csv(a.v15e_dir/'monitor.csv'); df=df[(df.variant=='KF-site')&df.target.isin(sites)&df.seed.isin(seeds)]; groups=df.groupby(KEY,sort=True); folds={r['name']:r['test'] for r in ref['folds']}; er=[]; flags=[]; runs=[]; cal=[]; prefix={}; maxerr=0.
    expected=2*2*len(sites)*len(seeds)*2*len(ref['scenarios']);
    if len(groups)!=expected or df.duplicated(KEY+['month']).any(): raise ValueError('Unexpected trajectory count')
    for k,g in groups:
        mode,fold,target,seed,nlab,scenario=k; months=folds[fold]; g=g.sort_values('month'); base=dict(zip(KEY,k)); seed=int(seed); nlab=int(nlab)
        if g.month.tolist()!=[m+1 for m in months]: raise ValueError('Wrong months')
        z,en=replay({m:caches[mode][target,m] for m in months},months,hp[mode,fold,target],seed,nlab,ref['targets'].index(target),scenario); diff=float(np.max(np.abs(z-g.z.to_numpy()))); maxerr=max(maxerr,diff)
        if diff>TOL or not np.array_equal(abs(z)>3,g.alarm.to_numpy(bool)): raise ValueError('V15E replay mismatch '+str(k))
        pk=k[:-1]; v=np.r_[z[:CAL],en[:CAL]]
        if pk in prefix and not np.allclose(prefix[pk],v,rtol=0,atol=1e-12): raise ValueError('Scenario leakage into calibration')
        prefix[pk]=v; fs,c=scores(z,en,nlab); cal.append(dict(**base,**c)); H=len(months)-CAL
        for j,(m,zz,ee,f) in enumerate(zip(months,z,en,fs)):
            er.append(dict(**base,month=m+1,z=float(zz),energy=float(ee),reference_error=float(abs(zz-g.z.iloc[j])),calibration=j<CAL))
            for method,(score,alarm,eligible) in f.items(): flags.append(dict(**base,month=m+1,detector=method,score=float(score),alarm=alarm,eligible=eligible))
        for method in METHODS:
            hits=[j for j in range(CAL,len(fs)) if fs[j][method][1]]; active=[j for j in hits if scenario!='none' and (scenario!='recurrent_1' or (j-CAL)%4<2)]; delay=hits[0]-CAL if hits else -1; runs.append(dict(**base,detector=method,post_alarm=bool(hits),active_alarm=bool(active),any_alarm=any(f[method][1] for f in fs),delay=delay,censored_delay=delay if hits else H))
    r=pd.DataFrame(runs); summary,criteria=summarize(r); outputs={'innovations':pd.DataFrame(er),'decisions':pd.DataFrame(flags),'trajectories':r,'calibration':pd.DataFrame(cal),'summary':summary,'criteria':criteria,'paired_bootstrap':paired(r)}
    for name,tab in outputs.items(): tab.to_csv(out/(name+'.csv'),index=False)
    write(out/'environment.json',dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform())); write(out/'status.json',dict(status='complete',plan_sha256=a.plan_sha256,full=p['full'],trajectory_count=expected,max_replay_error=maxerr,reference_alarms_equal=True,calibration_prefix_equal=True,rows={k:len(v) for k,v in outputs.items()},secure_operations=0)); print('REPLAY PASS',maxerr,'TRAJECTORIES',expected,flush=True); print(criteria[criteria['mode']=='full'].to_string(index=False)); print('SAVED',out)
if __name__=='__main__': main()
