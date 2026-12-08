"""Secure pooled Ridge comparator, matched to archived fixed-roster FedAvg fits."""
import argparse, hashlib, json, shutil, sys, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'correction_v13_weight_smpc')); import run_weight_smpc as ws
from ridge_lab import run_lab, d, v
from ridge_math import statistics, solve_stats
w=ws.w; TOL=1e-5

def names(dataset):
    return ('v13_weight_smpc' if dataset=='weight' else 'v12d')

def freeze(dataset,ref,secure,full):
    base=ws.freeze(ref,True) if dataset=='weight' else d.freeze('bdg2',ref,True)
    tag=names(dataset); sp=secure/(tag+'_plan.json'); sr=secure/(tag+'_results.json'); old=v.read(sr)
    if v.read(sp)!=json.loads(json.dumps(base)) or old['plan_sha256']!=v.sha(sp) or not old['all_equivalent']: raise ValueError('Archived secure FedAvg plan mismatch')
    def key(r): return (r['fold'],r['target'],r['seed'])
    results={key(r):r for r in old['fits']}
    if len(results)!=len(old['fits']) or len(results)!=(80 if dataset=='weight' else 150): raise ValueError('Incomplete secure reference')
    fits=[]; hashes={}
    for f in base['fits']:
        i=f['info']; k=(i['fold'],i['target'],f['seed']); r=results[k]; cp=secure/'checkpoints'/f'fold{k[0]}_{k[1]}_seed{k[2]}.json'
        if v.read(cp)!=r or r['plan_sha256']!=v.sha(sp) or not r['pass_equivalence'] or not r['secure']['isolated'] or r['config']!=f['config'] or r['donors']!=i['donors']: raise ValueError('Secure checkpoint mismatch')
        hashes[cp.name]=v.sha(cp)
        if full or (k[2]==0 and sum(x['info']['fold']==k[0] for x in fits)<2): fits.append(f)
    files=sorted(HERE.glob('*.py'))
    return dict(protocol='secfed-v14d-secure-ridge-1',dataset=dataset,full=full,fits=fits,reference=base,secure_plan_sha256=v.sha(sp),secure_results_sha256=v.sha(sr),secure_checkpoint_hashes=hashes,source_hashes={f.name:v.sha(f) for f in files},tolerance=TOL,rule='Same donor rows, same FedAvg-selected alpha, unpenalized intercept, pooled sample-weighted objective. Compare regional model only, no retuning or personalization. Four secure sums (means, variance, packed normal equations, donor MSE); trusted preparer and host; authorized aggregate sufficient-statistics disclosure. Pilot first two targets per fold by original frozen hash order, seed zero.')

def compare(st,dataset,f,old,timeout,isolated=True):
    i=f['info']; fold=i['fold']; target=i['target']; seed=f['seed']; cut=(w.FOLDS if dataset=='weight' else v.FOLDS['bdg2'])[fold][1]; rows={n:st.train[(cut,n,seed)] for n in i['donors']}; counts={n:len(a) for n,a in rows.items()}; N=sum(counts.values()); prefix=st.prefix[(cut,target)][:0]; m={'all':np.sum(list(st.eval[(fold,'test',target)].values()),axis=0)}
    if counts!=old['counts'] or target in rows or len(rows)<3: raise ValueError('Roster/row count mismatch')
    p=dict(dataset=dataset,fold=fold,target=target,seed=seed,config=f['config'],counts=counts,dimension=next(iter(rows.values())).shape[1]-1)
    start=time.perf_counter(); pool=np.vstack(list(rows.values())); sc=v.scaler(pool[:,:-1]); x,y=v.xy(pool,sc); alpha=f['config']['alpha']; exact=v.ridge(x,y,alpha); stat=sum(statistics(*v.xy(a,sc),N) for a in rows.values()); direct,condition=solve_stats(stat,len(exact),alpha); plain_wall=time.perf_counter()-start
    plain_rmse=v.err(exact,sc,m); fed=old['secure']; fed_sc=(np.array(fed['mean']),np.array(fed['sd'])); fed_w=np.array(fed['model']); fed_rmse=v.err(fed_w,fed_sc,m); old_rmse=next(r['rmse']['fed_global'] for r in fed['target_scores'] if r['cap']==0)
    if abs(fed_rmse-old_rmse)>TOL or max(np.max(np.abs(sc[0]-fed_sc[0])),np.max(np.abs(sc[1]-fed_sc[1])))>TOL: raise ValueError('FedAvg reference replay mismatch')
    s=run_lab(p,rows,prefix,m,timeout,isolated=isolated); sw=np.array(s['model']); ssc=(np.array(s['mean']),np.array(s['sd'])); sec_rmse=s['target_scores']['rmse']; donor=float(np.sqrt(np.mean((x@exact[:-1]+exact[-1]-y)**2)))
    deltas=dict(parameter=float(np.max(np.abs(sw-exact))),sufficient_statistics=float(np.max(np.abs(direct-exact))),scaler=float(np.max(np.abs(np.array(sc)-np.array(ssc)))),target_rmse=abs(sec_rmse-plain_rmse),donor_rmse=abs(s['donor_rmse']-donor),label_mean=abs(s['label_mean']-float(y.mean())))
    def objective(model,scale):
        xx,yy=v.xy(pool,scale); return float(np.mean((xx@model[:-1]+model[-1]-yy)**2)+alpha*np.sum(model[:-1]**2))
    return dict(fold=fold,target=target,seed=seed,alpha=alpha,counts=counts,test_rows=v.count(m),plain_ridge_rmse=plain_rmse,secure_ridge_rmse=sec_rmse,secure_fedavg_rmse=fed_rmse,plain_ridge_objective=objective(exact,sc),secure_ridge_objective=objective(sw,ssc),secure_fedavg_objective=objective(fed_w,fed_sc),deltas=deltas,condition=condition,pass_equivalence=max(deltas.values())<=TOL,plain_ridge_wall_sec=plain_wall,ridge_frame_bytes=sum(r['frame_bytes'] for r in s['rounds']),fedavg_frame_bytes=old['frame_bytes'],fedavg_operations=len(fed['rounds']),fedavg_secure_wall_sec=fed['secure_wall_sec'],fedavg_provision_wall_sec=fed['provision_wall_sec'],secure=s)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--dataset',choices=['weight','bdg2'],required=True); ap.add_argument('--phase',choices=['freeze','test'],required=True); ap.add_argument('--reference-dir',type=Path,required=True); ap.add_argument('--secure-reference-dir',type=Path,required=True); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--full',action='store_true'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v14d_plan.json'; plan=freeze(a.dataset,a.reference_dir,a.secure_reference_dir,a.full)
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        v.atomic(pp,plan); print('FROZEN',pp,'SHA256:',v.sha(pp),'fits:',len(plan['fits'])); return
    if not a.dataset_dir or not a.plan_sha256 or v.sha(pp)!=a.plan_sha256 or v.read(pp)!=json.loads(json.dumps(plan)): raise ValueError('Frozen plan mismatch')
    if sys.platform!='linux' or not shutil.which('bwrap'): raise RuntimeError('Linux + Bubblewrap required; no fallback')
    if a.dataset=='weight':
        st,audit=w.load_weight(a.dataset_dir); cov=w.coverage(st,w.plan()['sites'])
        if json.loads(json.dumps(audit))!=v.read(a.reference_dir/'weight_audit.json'): raise ValueError('Weight audit mismatch')
    else: st=v.load_bdg(a.dataset_dir); cov=v.coverage(st,'bdg2',v.plan('bdg2')['sites'])
    if cov!=v.read(a.reference_dir/'coverage.json'): raise ValueError('Coverage mismatch')
    old={(r['fold'],r['target'],r['seed']):r for r in v.read(a.secure_reference_dir/(names(a.dataset)+'_results.json'))['fits']}; ck=out/'checkpoints'; ck.mkdir(exist_ok=True); results=[]
    for j,f in enumerate(plan['fits']):
        i=f['info']; k=(i['fold'],i['target'],f['seed']); cp=ck/f'fold{k[0]}_{k[1]}_seed{k[2]}.json'
        if cp.exists():
            r=v.read(cp)
            if r['plan_sha256']!=v.sha(pp) or (r['fold'],r['target'],r['seed'])!=k: raise ValueError('Stale checkpoint')
        else:
            r=compare(st,a.dataset,f,old[k],a.timeout); r['plan_sha256']=v.sha(pp); v.atomic(cp,r)
        results.append(r); print(f'{j+1}/{len(plan["fits"])} {k}: equivalent={r["pass_equivalence"]} Ridge={r["secure_ridge_rmse"]:.6f} FedAvg={r["secure_fedavg_rmse"]:.6f}',flush=True)
    ok=all(r['pass_equivalence'] for r in results); v.atomic(out/'v14d_results.json',dict(plan_sha256=v.sha(pp),fits=results,all_equivalent=ok)); v.write_csv(out/'v14d_summary.csv',[{**{k:x for k,x in r.items() if k not in ('secure','counts','deltas')},**{f'delta_{k}':x for k,x in r['deltas'].items()},'ridge_operations':len(r['secure']['rounds']),'ridge_secure_wall_sec':r['secure']['secure_wall_sec'],'ridge_provision_wall_sec':r['secure']['provision_wall_sec']} for r in results]); print('SAVED',out,'all equivalent:',ok)
    if not ok: raise SystemExit(1)
if __name__=='__main__': main()
