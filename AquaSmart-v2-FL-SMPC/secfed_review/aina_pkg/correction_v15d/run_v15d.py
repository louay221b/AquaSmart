"""Guarded V15C commissioning and separate regional DP utility experiment."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,sqlite3,subprocess,sys,tempfile,shutil
from pathlib import Path
from contextlib import closing
import numpy as np,pandas as pd
from cache_io import load_cache,pack
from ss_math import plain,PHASES
from ss_eval import evaluate
from ss_lab import run_lab
from release_guard import policy_for
from dp_regional import study,EPS
HERE=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def plan(full):
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.md') and '__pycache__' not in p.parts)
    return dict(protocol='secfed-v15d-guard-v1',full=full,source_sha256={p.relative_to(HERE).as_posix():sha(p) for p in files},target='Bear',release_id='bdg2-2016-commissioning-01',seeds=list(range(20)) if full else [0,1],eval_seeds=list(range(5)) if full else [0],epsilon=list(EPS),tolerance=1e-7,scope='One trusted-authorized fixed donor cohort. Guard attempts on same persistent site ledgers. Separate plaintext DP utility simulation with public fixed scaler, fixed counts, replace-one adjacency. No whole-twin DP claim.')

def attacks(state,rows,p,release,out):
    records=[]; plan_path=state/'plan.json'; names=sorted(rows)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for n in names:
            st=state/n; ledger=st/'ledger/ledger.sqlite'; data=tmp/'train.npy'; np.save(data,rows[n],allow_pickle=False)
            def attempt(kind,pp=plan_path,policy=st/'policy.json',rid=release,dd=data):
                cmd=[sys.executable,str(HERE/'release_guard.py'),'--plan',str(pp),'--policy',str(policy),'--ledger',str(ledger),'--input',str(dd),'--site',n,'--release-id',rid]
                r=subprocess.run(cmd,capture_output=True,text=True,timeout=35); records.append(dict(site=n,kind=kind,denied=r.returncode==23,returncode=r.returncode,message=r.stdout.strip()));
                if r.returncode!=23: raise RuntimeError('Guard did not explicitly deny '+kind+': '+r.stderr)
            attempt('replay_after_restart')
            # The 14 alternative cohorts are each checked at every remaining donor.
            for removed in names:
                if removed==n: continue
                changed={**p,'counts':{k:v for k,v in p['counts'].items() if k!=removed}}; pp=tmp/'changed.json'; write(pp,changed); attempt('drop_'+removed,pp)
            attempt('caller_version_alias',rid=release+'-alias')
            # Even a newly provisioned policy with a different ID cannot reuse the exact snapshot in the same ledger.
            pp=tmp/'alias_policy.json'; write(pp,policy_for(plan_path,data,n,release+'-alias')); attempt('approved_alias_same_snapshot',policy=pp,rid=release+'-alias')
            bad=rows[n].copy(); bad[0,0]+=.125; dd=tmp/'changed.npy'; np.save(dd,bad,allow_pickle=False); attempt('modified_snapshot',dd=dd)
            with closing(sqlite3.connect(ledger)) as c:
                if c.execute('SELECT count(*) FROM releases').fetchone()[0]!=1: raise RuntimeError('Unexpected ledger entries')
    pd.DataFrame(records).to_csv(out/'guard_attempts.csv',index=False); return records

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',choices=['freeze','run'],required=True); ap.add_argument('--full',action='store_true'); ap.add_argument('--cache',type=Path); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--plan-sha256'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15d_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise SystemExit('Existing plan: choose new output directory')
        write(pp,plan(a.full)); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not a.cache or not a.plan_sha256 or not pp.is_file(): ap.error('run requires cache and frozen plan hash')
    f=json.loads(pp.read_text());
    if sha(pp)!=a.plan_sha256 or f!=plan(f['full']): raise SystemExit('Plan/source mismatch')
    if not shutil.which('bwrap'): raise SystemExit('Bubblewrap required')
    if (out/'status.json').exists() or (out/'site_state').exists(): raise SystemExit('Existing state: never reset ledger automatically')
    try:
        good,data=load_cache(a.cache); t=f['target']; rows={s:pack(data,s,range(12)) for s in good if s!=t}; test=pack(data,t,range(12,24)); p=dict(target=t,target_index=good.index(t),seeds=f['eval_seeds'],counts={k:len(v) for k,v in rows.items()},config={'rounds':5,'alpha':.1},dimension=7)
        q=plain(rows); q['target_scores']=evaluate(test,q,p); s=run_lab(p,rows,np.empty((0,9)),{'all':test},a.timeout,True,out/'site_state',f['release_id']);
        diffs={k:float(np.max(np.abs(np.asarray(q[k])-np.asarray(s[k])))) for k in ('mean','sd','model','noise','nu0','prior_diag','drift_diag')};
        for kind in ('rmse','monitor','cover'):
            x=pd.DataFrame(q['target_scores'][kind]); y=pd.DataFrame(s['target_scores'][kind]); nums={'rmse':['rmse'],'monitor':['z','alarm'],'cover':['cover','width']}[kind]; keys=[c for c in x.columns if c not in nums]; x=x.set_index(keys).sort_index(); y=y.set_index(keys).sort_index();
            if not x.index.equals(y.index): raise ValueError('Score keys differ')
            for v in nums: diffs[kind+'_'+v]=float(np.max(np.abs(x[v].to_numpy(float)-y[v].to_numpy(float))))
        if max(diffs.values())>f['tolerance'] or s['tls_versions']!=['TLSv1.3'] or not s['namespace_verification']['all_actors_live'] or [(r['phase'],r['dimension']) for r in s['rounds']]!=list(PHASES) or any(r['n_masked_uploads']!=14 for r in s['rounds']): raise ValueError('Secure evidence mismatch')
        write(out/'guarded_session.json',dict(comparison=diffs,secure=s)); print('GUARDED COMMISSIONING PASS',max(diffs.values()),flush=True)
        attempts=attacks(out/'site_state',rows,p,f['release_id'],out); print('GUARD DENIALS',len(attempts),'/',len(attempts),flush=True)
        # DP utility is evaluated offline, not through the exact-release guard or transport.
        dp=[]
        for target in good if f['full'] else good[:2]:
            rr={k:pack(data,k,range(12)) for k in good if k!=target}; tt=pack(data,target,range(12,24)); dp.extend(dict(target=target,**r) for r in study(rr,tt,f['seeds']))
        pd.DataFrame(dp).to_csv(out/'dp_regional_utility.csv',index=False); print('DP UTILITY rows',len(dp),flush=True)
        write(out/'status.json',dict(status='complete',guarded_sessions=1,operations=5,masked_uploads=70,guard_denials=len(attempts),dp_utility_rows=len(dp),max_difference=max(diffs.values()),whole_twin_dp=False))
    except Exception as e: write(out/'status.json',dict(status='failed',error=str(e))); raise
if __name__=='__main__': main()
