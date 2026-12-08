"""Replay frozen V13 weight fits using unmodified V12D isolated SMPC roles."""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'correction_v13_weight')); import run_weight as w
sys.path.insert(0,str(ROOT/'correction_v12d')); import run_v12d as d
v=w.v
TOL=d.TOL

def canonical(obj): return json.loads(json.dumps(obj))

def freeze(ref,full=False):
    pp=ref/'v13_weight_plan.json'; p=v.read(pp)
    if p!=canonical(w.plan()): raise ValueError('V13 Weight frozen plan/source mismatch')
    ph=v.sha(pp); cov=v.read(ref/'coverage.json'); result_path=ref/'v13_weight_results.json'; result=v.read(result_path)
    if result['plan_sha256']!=ph or result['coverage']!=cov: raise ValueError('Reference results/coverage mismatch')
    def key(r): return (r['fold'],r['target'],r['seed'],r['cap'])
    rs={key(r):r for r in result['records']}
    if len(rs)!=len(result['records']): raise ValueError('Duplicate reference records')
    seen=set(); fits=[]; checkpoint_hashes={}
    for fold in range(len(w.FOLDS)):
        eligible=sorted([x for x in cov if x['eligible'] and x['fold']==fold],key=lambda x:hashlib.sha256(f"v13-weight-smpc|{fold}|{x['target']}".encode()).hexdigest())
        if not eligible: raise ValueError('No eligible target in fold')
        for j,info in enumerate(eligible):
            cp=ref/'checkpoints'/f"fold{fold}_{info['target']}.json"; c=v.read(cp); ch=v.sha(cp); checkpoint_hashes[cp.name]=ch
            if c['plan_sha256']!=ph or c['info']!=info: raise ValueError('Reference checkpoint mismatch')
            expected={(fold,info['target'],seed,cap) for seed in w.SEEDS for cap in info['caps']}
            actual={key(r) for r in c['records']}
            if expected!=actual or len(actual)!=len(c['records']) or seen&actual: raise ValueError('Reference checkpoint scenario coverage mismatch')
            for r in c['records']:
                if {k:x for k,x in r.items() if k!='daily'}!=rs[key(r)]: raise ValueError('Checkpoint differs from consolidated results')
            seen.update(actual)
            if not full and j>=2: continue
            for seed in (w.SEEDS if full else (0,)):
                rr=[r for r in c['records'] if r['seed']==seed]
                fits.append(dict(info=info,seed=seed,config=c['tuning']['config'],selections={str(r['cap']):r['selection'] for r in rr},checkpoint_sha256=ch))
    if seen!=set(rs): raise ValueError('Reference contains unmatched records')
    files=[Path(__file__)]+[ROOT/'correction_v12d'/n for n in ('run_v12d.py','secure_roles.py','target_eval.py','enrollment_v12d.py')]+[d.TWIN/'correction_v11'/n for n in ('run_lab.py','roles.py','settings.py','enrollment.py')]+[d.TWIN/'correction_v7/vendor/fl_smpc'/n for n in ('secure_aggregation.py','secure_aggregation_v44.py','tls_secagg_v45.py')]
    return dict(protocol='secfed-v13-weight-fixed-roster-transfer-1',dataset='weight',full=full,reference_plan_sha256=ph,coverage_sha256=v.sha(ref/'coverage.json'),reference_results_sha256=v.sha(result_path),reference_audit_sha256=v.sha(ref/'weight_audit.json'),reference_checkpoint_hashes=checkpoint_hashes,hashes={f.relative_to(ROOT).as_posix():v.sha(f) for f in files},tolerance=TOL,fits=fits,rule='Exact frozen V13 weight configurations and selections. Pilot: 2 targets per fold by stable SHA256 order, seed 0; full: all eligible fits. Fixed roster, trusted offline preparer/verifier/host, noncolluding honest-but-curious coordinator; no dropout recovery.')

def compare(st,fit,ref,timeout):
    # V12D compare is dataset-generic except for its calendar lookup. Supply
    # the weight calendar only for the duration of this call, never edit V12D.
    if 'weight' in v.FOLDS: raise RuntimeError('Unexpected pre-existing weight calendar')
    v.FOLDS['weight']=w.FOLDS
    try: return d.compare(st,'weight',fit,ref,timeout)
    finally: del v.FOLDS['weight']

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--phase',choices=['freeze','test'],required=True); ap.add_argument('--reference-dir',type=Path,required=True); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--full',action='store_true'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args()
    out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v13_weight_smpc_plan.json'; current=freeze(a.reference_dir,a.full)
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        v.atomic(pp,current); print('FROZEN',pp,'SHA256:',v.sha(pp),'fits:',len(current['fits']),'rounds:',sum(f['config']['rounds'] for f in current['fits'])); return
    if not a.dataset_dir or not a.plan_sha256 or v.sha(pp)!=a.plan_sha256 or v.read(pp)!=current: raise ValueError('Frozen plan mismatch')
    if sys.platform!='linux' or not shutil.which('bwrap'): raise RuntimeError('Linux + Bubblewrap required; no non-isolated fallback')
    st,audit=w.load_weight(a.dataset_dir); cov=w.coverage(st,w.plan()['sites'])
    if canonical(audit)!=v.read(a.reference_dir/'weight_audit.json') or cov!=v.read(a.reference_dir/'coverage.json'): raise ValueError('Weight audit/coverage differs from reference')
    ck=out/'checkpoints'; ck.mkdir(exist_ok=True); results=[]
    for j,fit in enumerate(current['fits']):
        info=fit['info']; cp=ck/f"fold{info['fold']}_{info['target']}_seed{fit['seed']}.json"
        if cp.exists():
            r=v.read(cp)
            if r['plan_sha256']!=v.sha(pp) or (r['fold'],r['target'],r['seed'])!=(info['fold'],info['target'],fit['seed']) or r['config']!=fit['config'] or r['donors']!=info['donors']: raise ValueError('Stale checkpoint')
        else:
            r=compare(st,fit,a.reference_dir,a.timeout); r['plan_sha256']=v.sha(pp); v.atomic(cp,r)
        results.append(r); print(f"{j+1}/{len(current['fits'])} {r['target']} fold {r['fold']} seed {r['seed']}: equivalence={r['pass_equivalence']} delta={r['secure_max_rmse_delta']:.3g}",flush=True)
    ok=all(r['pass_equivalence'] for r in results)
    v.atomic(out/'v13_weight_smpc_results.json',dict(plan_sha256=v.sha(pp),fits=results,all_equivalent=ok))
    cols=['fold','target','seed','pass_equivalence','plain_replay_max_rmse_delta','secure_max_rmse_delta','max_round_parameter_delta','max_scaler_delta','label_mean_delta','donor_rmse_delta','frame_bytes','plain_compute_wall_sec']; v.write_csv(out/'v13_weight_smpc_summary.csv',[{**{k:r[k] for k in cols},'rounds':r['config']['rounds'],'secure_wall_sec':r['secure']['secure_wall_sec'],'provision_wall_sec':r['secure']['provision_wall_sec']} for r in results]); print('SAVED',out,'all equivalent:',ok)
    if not ok: raise SystemExit(1)
if __name__=='__main__': main()
