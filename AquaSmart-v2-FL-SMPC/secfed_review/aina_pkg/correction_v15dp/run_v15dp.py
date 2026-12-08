"""Two budgeted distributed releases plus offline paired utility study. No target privacy claim."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import argparse,hashlib,json,sqlite3,shutil,sys,tempfile
from pathlib import Path
from contextlib import closing
import numpy as np,pandas as pd
from cache_io import load_cache,pack
from dp_math import EPS,DELTA,PHASES,simulate,sigma
from ss_math import plain
from ss_eval import evaluate
from ss_lab import run_lab
from budget_guard import initialize,reserve,policy_for,Denied,CAP_E,CAP_D
HERE=Path(__file__).resolve().parent

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def plan(full):
    files=sorted(p for p in HERE.rglob('*') if p.is_file() and p.suffix in ('.py','.csv','.md') and '__pycache__' not in p.parts)
    return dict(protocol='secfed-v15dp-monthly-v1',full=full,source_sha256={p.relative_to(HERE).as_posix():sha(p) for p in files},target='Bear',eps=list(EPS),delta=DELTA,seeds=list(range(5)) if full else [0],actual_releases=[1000,500],cap_e=CAP_E,cap_d=CAP_D,months=[f'2016-{i:02}' for i in range(1,13)],scope='Fixed public roster, site/month counts and public scaling. Replace one row within its fixed site/month stratum. Independent Gaussian noise at donors. Three SMPC outputs are postprocessing. Trusted host/provisioner, passive coordinator, noncolluding honest donors; no target DP; finite precision prototype.')
def config(good,t,rows,seeds,rid,e):
    return dict(target=t,target_index=good.index(t),seeds=seeds,counts={k:len(v) for k,v in rows.items()},month_counts={k:[int(np.sum(v[:,8]==m)) for m in range(12)] for k,v in rows.items()},config={'rounds':3},dimension=7,months=[f'2016-{i:02}' for i in range(1,13)],eps_units=e,delta_units=10000,release_id=rid)
def scores(test,h,p):
    r=evaluate(test,h,p); df=pd.DataFrame(r['rmse']); df=df[df['method']=='KF-site']; m=pd.DataFrame(r['monitor']); m=m[m['variant']=='KF-site']; c=pd.DataFrame(r['cover']); c=c[c['variant']=='KF-site']; out={}
    for (nl,delta),g in df.groupby(['nlab','delta']):
        mm=m[(m.nlab==nl)&(m.delta==delta)]; cc=c[(c.nlab==nl)&(c.delta==delta)]; out[int(nl),float(delta)]=dict(rmse=float(g.rmse.mean()),cover=float(cc.cover.mean()),width=float(cc.width.mean()),alarm=bool(mm[mm.month>=18].alarm.any()))
    return out

def denied_tests(out,rows,p,ledger_root):
    reports=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for site,a in rows.items():
            data=d/'a.npy'; np.save(data,a,allow_pickle=False); db=ledger_root/site/'ledger.sqlite'
            for kind,rid,e in [('replay','dp-release-1',1000),('budget_exhausted','dp-release-3',500)]:
                q={**p,'release_id':rid,'eps_units':e}; pp=d/'p.json'; pol=d/'policy.json'; write(pp,q); write(pol,policy_for(pp,data,site,rid)); reason=None
                try: reserve(pol,db,pp,data,site,rid)
                except Denied as ex: reason=str(ex)
                expected='Replay' if kind=='replay' else 'Budget exceeded'
                if reason!=expected: raise RuntimeError('Unexpected denial '+str(reason))
                reports.append(dict(site=site,kind=kind,denied=True,reason=reason))
            with closing(sqlite3.connect(db)) as c:
                v=c.execute('SELECT month,SUM(eps),SUM(delta),COUNT(*) FROM charges GROUP BY month').fetchall()
            if len(v)!=12 or any(x[1:]!=(CAP_E,CAP_D,2) for x in v): raise RuntimeError('Budget evidence mismatch')
    pd.DataFrame(reports).to_csv(out/'denials.csv',index=False); return reports

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--phase',required=True,choices=['freeze','run']); ap.add_argument('--full',action='store_true'); ap.add_argument('--cache',type=Path); ap.add_argument('--output-dir',required=True,type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args(); out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True); pp=out/'v15dp_plan.json'
    if a.phase=='freeze':
        if pp.exists(): raise SystemExit('Choose fresh output dir')
        write(pp,plan(a.full)); print('FROZEN',pp,'SHA256:',sha(pp)); return
    if not a.cache or not a.plan_sha256: ap.error('cache and hash required')
    f=json.loads(pp.read_text());
    if sha(pp)!=a.plan_sha256 or f!=plan(f['full']): raise SystemExit('Plan/source mismatch')
    if not shutil.which('bwrap'): raise SystemExit('Bubblewrap required')
    if (out/'private_state').exists() or (out/'status.json').exists(): raise SystemExit('Existing run: never reset privacy ledgers')
    good,data=load_cache(a.cache); t=f['target']; rows={s:pack(data,s,range(12)) for s in good if s!=t}; test=pack(data,t,range(12,24)); private=out/'private_state'; private.mkdir(mode=0o700); ledger=private/'ledgers'; ledger.mkdir(mode=0o700)
    for s in rows:
        (ledger/s).mkdir(mode=0o700); initialize(ledger/s/'ledger.sqlite')
    try:
        sessions=[]
        for i,e in enumerate(f['actual_releases'],1):
            rid=f'dp-release-{i}'; p=config(good,t,rows,[0],rid,e); s=run_lab(p,rows,np.empty((0,9)),{'all':test},a.timeout,True,private/rid,rid,ledger)
            if s['tls_versions']!=['TLSv1.3'] or not s['namespace_verification']['all_actors_live'] or [(r['phase'],r['dimension']) for r in s['rounds']]!=list(PHASES) or any(r['n_masked_uploads']!=14 for r in s['rounds']): raise RuntimeError('Invalid secure evidence')
            # The target's evaluation is not a DP donor publication. Omit it from the public release evidence.
            s.pop('target_scores'); sessions.append(dict(release=rid,epsilon=e/1000,delta=DELTA,secure=s)); print('SECURE DP RELEASE',rid,'PASS',flush=True)
        write(out/'sessions.json',sessions); den=denied_tests(out,rows,p,ledger); print('DENIALS',len(den),'/',len(den),flush=True)
        # Separate research simulation. Never deploy these multiple alternative rosters or public seeds.
        utility=[]
        for t in good if f['full'] else good[:2]:
            rr={k:pack(data,k,range(12)) for k in good if k!=t}; tt=pack(data,t,range(12,24)); base=simulate(rr,None,np.random.default_rng(0)); old=plain(rr)
            for seed in f['seeds']:
                p=config(good,t,rr,[seed],'offline',1000); ref=scores(tt,base,p); oldscore=scores(tt,old,p)
                for eps in f['eps']:
                    hp=simulate(rr,eps,np.random.default_rng(100000*good.index(t)+seed)); sc=scores(tt,hp,p)
                    for (nl,d),v in sc.items():
                        b=ref[nl,d]; o=oldscore[nl,d]; utility.append(dict(target=t,seed=seed,nlab=nl,shift=d,epsilon=eps,delta=DELTA,**v,reference_rmse=b['rmse'],v15c_rmse=o['rmse'],reference_cover=b['cover'],v15c_cover=o['cover'],relative_change=v['rmse']/b['rmse']-1))
            print('UTILITY',t,'rows',len(utility),flush=True)
        pd.DataFrame(utility).to_csv(out/'utility.csv',index=False); write(out/'status.json',dict(status='complete',plan_sha256=a.plan_sha256,secure_releases=2,operations=6,masked_uploads=84,denials=len(den),utility_rows=len(utility),epsilon_composed=1.5,delta_composed=2e-5,donor_row_dp_scope=True,target_dp=False)); print('SAVED',out)
    except Exception as ex: write(out/'status.json',dict(status='failed',error=str(ex))); raise
if __name__=='__main__': main()
