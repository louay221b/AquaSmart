"""V15A: exact retrospective reproduction, not new scientific validation."""
import argparse, hashlib, json, os, pathlib, pickle, shutil, subprocess, sys, platform
import numpy as np
import pandas as pd
ROOT=pathlib.Path(__file__).resolve().parent
ORIG=ROOT/'original'
TASKS=[('test_secagg.py', [], []),('eb_pilot_ridgefix.py',[],['eb_pilot_results_ridgefix.csv']),('secure_lifecycle_fix.py',[],['secure_lifecycle_results_fix.csv','secure_lifecycle_cost_fix.csv']),('leakage_fix.py',[],['leakage_content_fix.csv','leakage_dp_fix.csv']),('loso_monitor.py',[],['loso_results.csv']),('monitor_seasonal.py',[],['monitor_seasonal_results.csv']),('ss_twin_pilot.py',[],['ss_twin_rmse.csv','ss_twin_monitor.csv','ss_twin_cover.csv']),('ss_twin_v2.py',[],['ss2_rmse.csv','ss2_monitor.csv','ss2_cover.csv','ss2_privacy.csv'])]
KEYS={
'eb_pilot_results_ridgefix.csv':['target','seed','n','method'],
'secure_lifecycle_results_fix.csv':['target','seed'],
'leakage_content_fix.csv':['site'], 'leakage_dp_fix.csv':['target','seed','clip','eps'],
'loso_results.csv':['target','seed','alpha'], 'monitor_seasonal_results.csv':['seed','scen','delta','var'],
'ss_twin_rmse.csv':['target','seed','nlab','delta','month','method'], 'ss_twin_monitor.csv':['target','seed','nlab','delta','month'], 'ss_twin_cover.csv':['target','seed','nlab','delta','month'],
'ss2_rmse.csv':['target','seed','nlab','delta','month','method'], 'ss2_monitor.csv':['variant','target','seed','nlab','delta','month'],'ss2_cover.csv':['variant','target','seed','nlab','delta','month'],'ss2_privacy.csv':['Unnamed: 0']}
ATOL=1e-7; RTOL=1e-7

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def write(p,o): p.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
def plan():
    return {'protocol':'V15A-reproduction-supervisor-v4','source_archive_sha256':'ec001a89ccb47e609e057c18d7176b1e378c13cef53628655db7b1a55df0c899','source_and_reference_sha256':{p.name:sha(p) for p in sorted(ORIG.iterdir()) if p.is_file()},'runner_sha256':sha(pathlib.Path(__file__)),'v6_manifest_sha256':sha(ROOT/'v6_bdg2_manifest.json'),'tasks':TASKS,'atol':ATOL,'rtol':RTOL,'data_policy':'Exact original sampling, compare raw CSV hashes against V6, no cache shipped, no tuning, no new claims','threads':1}
def compare(name, actual, expected):
    a,b=pd.read_csv(actual),pd.read_csv(expected)
    result={'file':name,'actual_rows':len(a),'reference_rows':len(b),'columns_match':list(a.columns)==list(b.columns),'differences':{},'match':False}
    if not result['columns_match'] or len(a)!=len(b): return result
    if name=='secure_lifecycle_cost_fix.csv':
        # Timing and session bytes are observations, not numerical reproduction criteria.
        cols=['round','K','d']; x=a[cols].value_counts().sort_index(); y=b[cols].value_counts().sort_index()
        result.update(match=bool(x.equals(y)), timing_and_bytes_excluded=True, actual_mean_seconds=float(a.sec.mean()),reference_mean_seconds=float(b.sec.mean()),actual_mean_bytes=float(a.bytes.mean()),reference_mean_bytes=float(b.bytes.mean())); return result
    keys=KEYS[name]
    if a.duplicated(keys).any() or b.duplicated(keys).any(): result['duplicate_keys']=True; return result
    a,b=a.set_index(keys).sort_index(),b.set_index(keys).sort_index()
    if not a.index.equals(b.index): result['keys_match']=False; return result
    result['keys_match']=True; ok=True
    for c in a.columns:
        x,y=a[c],b[c]
        if pd.api.types.is_bool_dtype(x) or pd.api.types.is_bool_dtype(y) or not (pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)):
            good=(x.eq(y)|(x.isna()&y.isna())).to_numpy(); d={'mismatches':int((~good).sum())}
        else:
            xx,yy=x.to_numpy(float),y.to_numpy(float); good=np.isclose(xx,yy,atol=ATOL,rtol=RTOL,equal_nan=True); finite=np.isfinite(xx)&np.isfinite(yy); d={'mismatches':int((~good).sum()),'max_abs_difference':float(np.max(np.abs(xx[finite]-yy[finite]))) if finite.any() else None}
        result['differences'][c]=d; ok=ok and bool(good.all())
    result['match']=ok; return result

def cache_audit(path,sites):
    # Only open our freshly generated cache, never a third-party pickle.
    with path.open('rb') as f: good,data=pickle.load(f)
    if good!=sites: raise ValueError(f'Unexpected eligible sites {good}')
    rows=[]
    for s in good:
        for m in range(24):
            a=data[s,m]
            if a.ndim!=2 or a.shape[1]!=8 or not (100<=len(a)<=1500) or not np.isfinite(a).all(): raise ValueError(f'Invalid cached block {s} {m}')
            rows.append({'site':s,'month':m+1,'rows':len(a),'array_sha256':hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()})
    return rows

def run_script(script,args,work,logs,env):
    print('RUN',script,*args,flush=True)
    with (logs/(script+'.log')).open('w',encoding='utf8') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(work/script),*args],cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace')
        for line in proc.stdout: print(line,end='',flush=True); log.write(line); log.flush()
        if proc.wait(): raise RuntimeError(f'{script} failed: inspect {log.name}')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['freeze','run'],required=True); ap.add_argument('--output-dir',type=pathlib.Path,required=True); ap.add_argument('--dataset-dir',type=pathlib.Path); ap.add_argument('--plan-sha256'); ap.add_argument('--work-dir',type=pathlib.Path); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15a_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise SystemExit('Plan already exists. Choose a new output directory.')
        write(pp,plan()); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not a.dataset_dir or not a.plan_sha256 or not a.work_dir: ap.error('run requires --dataset-dir --plan-sha256 --work-dir')
    if sha(pp)!=a.plan_sha256 or json.loads(pp.read_text())!=json.loads(json.dumps(plan())): raise SystemExit('Frozen plan/source/reference mismatch')
    work=a.work_dir.resolve(); dataset=a.dataset_dir.resolve()
    if work==out or out in work.parents or work in out.parents: raise SystemExit('Work and result directories must be separate')
    if work.exists(): raise SystemExit('Work directory already exists: choose a fresh one')
    if (out/'status.json').exists(): raise SystemExit('Use a fresh frozen output directory for a new run')
    manifest=json.loads((ROOT/'v6_bdg2_manifest.json').read_text())['audit']; raw={}
    for k,v in manifest['data'].items():
        p=dataset/(k+'.csv'); h=sha(p); raw[k]={'sha256':h,'bytes':p.stat().st_size,'matches_v6':h==v['sha256'] and p.stat().st_size==v['bytes']}
    write(out/'raw_data_check.json',raw)
    if not all(v['matches_v6'] for v in raw.values()): raise SystemExit('BDG2 does not match V6, send raw_data_check.json before proceeding')
    work.mkdir(parents=True); logs=out/'logs'; logs.mkdir(); results=out/'csv'; results.mkdir()
    import cryptography
    env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONHASHSEED='0',SECFED_BDG2_DIR=str(dataset)+os.sep)
    write(out/'environment.json',{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'cryptography':cryptography.__version__,'platform':platform.platform(),'threads':1})
    for p in ORIG.glob('*.py'): shutil.copy2(p,work/p.name)
    loader=work/'bdg2_load.py'; text=loader.read_text(); old="D0='/home/claude/work/bdg2/'"
    if text.count(old)!=1: raise ValueError('Unexpected loader source')
    loader.write_text(text.replace(old,"import os\nD0=os.environ['SECFED_BDG2_DIR']"),encoding='utf8')
    write(out/'executed_source_hashes.json',{p.name:sha(p) for p in sorted(work.glob('*.py'))})
    comparisons=[]; completed=[]
    try:
        run_script('bdg2_load.py',[],work,logs,env)
        ca=cache_audit(work/'bdg2_cache.pkl',manifest['eligible_for_training']); pd.DataFrame(ca).to_csv(out/'cache_coverage.csv',index=False); print('CACHE:',len(ca),'blocks;',sum(v['rows'] for v in ca),'rows',flush=True)
        for script,args,names in TASKS:
            run_script(script,args,work,logs,env)
            for name in names:
                shutil.copy2(work/name,results/name); comparisons.append(compare(name,results/name,ORIG/name))
            completed.append(script); write(out/'comparison.json',comparisons)
            print('COMPARISONS:',[(x['file'],x['match']) for x in comparisons[-len(names):]] if names else [],flush=True)
        # The legacy test prints outcomes rather than asserting them. Record it and enforce numerical checks separately.
        sec=pd.read_csv(results/'secure_lifecycle_results_fix.csv'); cols=[c for c in sec if c.startswith('d_')]; sec_ok=bool(len(sec)==45 and sec.same_alpha.all() and (sec[cols].max()<=ATOL).all())
        checks={'secure_sessions':len(sec),'all_alpha_match':bool(sec.same_alpha.all()),'max_differences':{c:float(sec[c].max()) for c in cols},'within_tolerance':sec_ok}
        write(out/'secure_checks.json',checks)
        write(out/'status.json',{'completed':completed,'all_reference_comparisons_match':all(x['match'] for x in comparisons),'secure_checks_pass':sec_ok,'status':'complete','scope':'Reproduction of supervisor prototype, not isolated V14 deployment'})
    except Exception as e:
        write(out/'status.json',{'completed':completed,'status':'failed','error':str(e)}); raise
    print('SAVED',out,flush=True)
if __name__=='__main__': main()
