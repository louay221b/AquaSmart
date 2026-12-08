"""Reproduce frozen V12C fits with V11 independent, signed mTLS masked aggregation.
Trusted offline preparer/verifier; no coordinator access to raw rows, clear individual updates or target calibration.
Linux + Bubblewrap required for actual campaign. No unsafe fallback.
"""
from __future__ import annotations
import argparse, hashlib, json, os, secrets, selectors, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; TWIN=ROOT/'SecFed_Digital_Twin_code'
sys.path.insert(0,str(ROOT/'correction_v12c')); import run_v12c as v
sys.path.insert(0,str(TWIN/'correction_v11')); import run_lab as lab
from target_eval import evaluate
TOL=1e-5

def freeze(dataset,ref,full=False):
    pp=ref/'v12c_plan.json'; p=v.read(pp)
    if p!=json.loads(json.dumps(v.plan(dataset))): raise ValueError('V12C plan/source mismatch')
    cov=v.read(ref/'coverage.json'); fits=[]
    for fold in range(2):
        eligible=sorted([x for x in cov if x['eligible'] and x['fold']==fold],key=lambda x:hashlib.sha256(f"v12d|{dataset}|{fold}|{x['target']}".encode()).hexdigest())
        if not eligible: raise ValueError('No eligible fits')
        for info in (eligible if full else eligible[:2]):
            cp=ref/'checkpoints'/f"fold{fold}_{info['target']}.json"; c=v.read(cp)
            if c['plan_sha256']!=v.sha(pp) or c['info']!=info: raise ValueError('Checkpoint mismatch')
            for seed in (v.SEEDS if full else (0,)):
                rs=[r for r in c['records'] if r['seed']==seed]
                if not rs or any(r['target']!=info['target'] or r['fold']!=fold for r in rs): raise ValueError('Reference records mismatch')
                fits.append(dict(info=info,seed=seed,config=c['tuning']['config'],selections={str(r['cap']):r['selection'] for r in rs},checkpoint_sha256=v.sha(cp)))
    files=[HERE/n for n in ('run_v12d.py','secure_roles.py','target_eval.py','enrollment_v12d.py')]+[TWIN/'correction_v11'/n for n in ('run_lab.py','roles.py','settings.py','enrollment.py')]+[TWIN/'correction_v7/vendor/fl_smpc'/n for n in ('secure_aggregation.py','secure_aggregation_v44.py','tls_secagg_v45.py')]
    return dict(protocol='secfed-v12d-fixed-roster-transfer-1',dataset=dataset,full=full,v12c_plan_sha256=v.sha(pp),coverage_sha256=v.sha(ref/'coverage.json'),hashes={f.relative_to(ROOT).as_posix():v.sha(f) for f in files},tolerance=TOL,fits=fits,rule='Pilot: first two eligible targets per fold by stable SHA256 order, seed 0; no selection on outer scores. Full: all eligible target/fold/seed fits. Trusted preparer and offline verifier, no dropout recovery; fixed roster, noncolluding honest-but-curious coordinator.')

def stage(code):
    for folder,files in lab.FILES.items():
        dst=code/folder; dst.mkdir(parents=True,exist_ok=True)
        for f in files: shutil.copyfile(TWIN/folder/f,dst/f)
    for f in ('secure_roles.py','target_eval.py','enrollment_v12d.py'): shutil.copyfile(HERE/f,code/'correction_v11'/f)
    (code/'correction_v12c').mkdir(); shutil.copyfile(ROOT/'correction_v12c/run_v12c.py',code/'correction_v12c/run_v12c.py')

def run_lab(p,rows,prefix,m,timeout,isolated=True):
    # isolated=False only exposed for synthetic integration tests, never CLI.
    with tempfile.TemporaryDirectory(prefix='secfed-v12d-') as tmp:
        root=Path(tmp); public=root/'public'; public.mkdir(); code=root/'code'; stage(code); inbox=root/'inbox'; inbox.mkdir(); dirs={}; jobs={}; logs={}
        v.atomic(public/'plan.json',p)
        # Reuse V11 offline enrollment format solely for certificate issuance.
        v.atomic(public/'enroll.json',dict(protocol='secfed-v11-aqua-fixed-roster',sites={n:{'train':k,'test':1} for n,k in p['counts'].items()},runs=[{'seed':0}]))
        def cmd(args,*mounts):
            if isolated: return lab.bwrap(code,args,*mounts)
            mapping={dest:str(src) for _,src,dest in mounts}
            def replace(x):
                for dest,src in sorted(mapping.items(),key=lambda z:-len(z[0])):
                    if x==dest or x.startswith(dest+'/'): return src+x[len(dest):]
                return x
            return [sys.executable,str(code/'correction_v11'/args[0]),*[replace(x) for x in args[1:] if x!='--isolated']]
        names=list(p['counts']); t=time.perf_counter()
        for n in ['coordinator',*names]:
            actor=root/n; priv=actor/'secrets'; output=actor/'output'; req=inbox/n
            for a in (priv,output,req): a.mkdir(parents=True,mode=0o700)
            dirs[n]=(priv,output,req)
            subprocess.run(cmd(['enrollment_v12d.py','enroll',n,'/secrets','/request'],('--bind',priv,'/secrets'),('--bind',req,'/request')),check=True,timeout=timeout)
            if n!='coordinator': np.save(actor/'train.npy',rows[n],allow_pickle=False)
        subprocess.run(cmd(['enrollment_v12d.py','issue','/public/enroll.json','/inbox','/public'],('--bind',public,'/public'),('--bind',inbox,'/inbox')),check=True,timeout=timeout)
        provision=time.perf_counter()-t; runid=secrets.token_hex(16); common=['--plan','/public/plan.json','--run-id',runid,'--ca','/public/ca.pem','--identities','/public/identities.json','--cert','/credentials/tls.crt','--tls-key','/secrets/tls.pem','--timeout',str(timeout),'--isolated']
        def launch(n,args,*extra):
            priv,out,req=dirs[n]; log=root/(n+'.log'); logs[n]=log
            with log.open('wb') as f:
                return subprocess.Popen(cmd(['secure_roles.py',*args,*common],('--ro-bind',public,'/public'),('--ro-bind',priv,'/secrets'),('--ro-bind',req/'tls.crt','/credentials/tls.crt'),('--bind',out,'/output'),*extra),stdout=subprocess.PIPE if n=='coordinator' else f,stderr=f,text=True,stdin=subprocess.DEVNULL)
        try:
            t=time.perf_counter(); jobs['coordinator']=launch('coordinator',['coordinator','--port','0','--output','/output/server.json']); srv=jobs['coordinator']
            with selectors.DefaultSelector() as sel:
                sel.register(srv.stdout,selectors.EVENT_READ); line=srv.stdout.readline() if sel.select(timeout) else ''
            if not line.startswith('READY '): raise RuntimeError('Coordinator failed: '+logs['coordinator'].read_text())
            port=line.split()[1]
            for n in names: jobs[n]=launch(n,['donor','--port',port,'--site',n,'--input','/input/train.npy','--identity-key','/secrets/identity.pem'],('--ro-bind',root/n/'train.npy','/input/train.npy'))
            for n,job in jobs.items():
                if job.wait(timeout=timeout*(p['config']['rounds']+4))!=0: raise RuntimeError('Worker failed '+n+': '+ '\n'.join(k+': '+p.read_text() for k,p in logs.items()))
            wall=time.perf_counter()-t; server_path=dirs['coordinator'][1]/'server.json'; s=v.read(server_path)
            if isolated:
                ns={'coordinator':[s['isolation'][k] for k in ('mount_namespace','pid_namespace')]}
                for n in names:
                    line=logs[n].read_text().strip().splitlines()[-1].split()
                    if line[0]!='SITE_NS' or len(line)!=3: raise ValueError('Missing namespace evidence')
                    ns[n]=line[1:]
                target=root/'target_input.npz'; np.savez(target,prefix=prefix,moment=m['all']); out=root/'target_output'; out.mkdir()
                r=subprocess.run(cmd(['target_eval.py'],('--ro-bind',public,'/public'),('--ro-bind',server_path,'/aggregate/server.json'),('--ro-bind',target,'/input/target.npz'),('--bind',out,'/output')),capture_output=True,text=True,timeout=timeout,check=True)
                line=r.stdout.strip().splitlines()[-1].split()
                if line[0]!='TARGET_NS' or len(line)!=3: raise ValueError('Missing target namespace evidence')
                ns['target']=line[1:]
                if any(len({ns[k][i] for k in ['coordinator',*names]})!=len(names)+1 for i in (0,1)): raise ValueError('Namespace separation failed')
                scored=v.read(out/'target.json'); s['namespace_evidence']=ns
            else:
                g=(np.array(s['model']),(np.array(s['mean']),np.array(s['sd'])),s['label_mean'],s['donor_rmse']); scored=evaluate(prefix,m,g,p)
            s.update(run_id=runid,provision_wall_sec=provision,secure_wall_sec=wall,isolated=isolated,target_scores=scored)
            return s
        finally:
            for job in jobs.values():
                if job.poll() is None: job.kill()
                job.wait()
                if job.stdout: job.stdout.close()

def compare(st,dataset,fit,ref,timeout):
    info=fit['info']; i=info['fold']; target=info['target']; seed=fit['seed']; donors=info['donors']; cut=v.FOLDS[dataset][i][1]; core=v.original_core(); conf=fit['config']; rows={n:st.train[(cut,n,seed)] for n in donors}; prefix=st.prefix[(cut,target)]; m={'all':np.sum(list(st.eval[(i,'test',target)].values()),axis=0)}
    if target in rows or len(rows)<3: raise ValueError('Bad donor roster')
    p=dict(dataset=dataset,fold=i,target=target,seed=seed,config=conf,counts={n:len(a) for n,a in rows.items()},dimension=prefix.shape[1]-1,selections=fit['selections'])
    start=time.perf_counter(); pooled=np.vstack(list(rows.values())); sc=v.scaler(pooled[:,:-1]); sites={n:(v.xy(a,sc),v.xy(a,sc)) for n,a in rows.items()}; core.P=pooled.shape[1]; fit_plain=core.fedavg(sites,donors,conf['alpha'],seed,T=conf['rounds'],lr=conf['lr'],epochs=conf['epochs'],mode='plain',track=True); trace=fit_plain['hist']; w=fit_plain['w']; y=pooled[:,-1]; pred=np.concatenate([core.pred(w,sites[n][0][0]) for n in donors]); g=(w,sc,float(y.mean()),float(np.sqrt(np.mean((pred-y)**2)))); plain_wall=time.perf_counter()-start; plain=evaluate(prefix,m,g,p)
    cp=ref/'checkpoints'/f'fold{i}_{target}.json'; old={r['cap']:r['rmse'] for r in v.read(cp)['records'] if r['seed']==seed}
    def delta(a,b):
        if set(a)!=set(b): raise ValueError('Method coverage mismatch')
        return max(abs(a[k]-b[k]) for k in a)
    if set(old)!={r['cap'] for r in plain}: raise ValueError('Cap coverage mismatch')
    old_diff=max(delta(r['rmse'],old[r['cap']]) for r in plain)
    if old_diff>TOL: raise ValueError(f'Plain replay differs from V12C by {old_diff}; inspect software versions/preprocessing')
    s=run_lab(p,rows,prefix,m,timeout); sec={r['cap']:r['rmse'] for r in s['target_scores']}; diff=max(delta(r['rmse'],sec[r['cap']]) for r in plain)
    model_diff=float(np.max(np.abs(np.array(trace)-np.array(s['history'])))); scale_diff=float(np.max(np.abs(np.array(sc)-np.array([s['mean'],s['sd']])))); label_diff=abs(g[2]-s['label_mean']); donor_rmse_diff=abs(g[3]-s['donor_rmse']);
    report=dict(fold=i,target=target,seed=seed,donors=donors,config=conf,counts=p['counts'],plain_scores=plain,plain_replay_max_rmse_delta=old_diff,secure_max_rmse_delta=diff,max_round_parameter_delta=model_diff,max_scaler_delta=scale_diff,label_mean_delta=label_diff,donor_rmse_delta=donor_rmse_diff,plain_compute_wall_sec=plain_wall,secure=s,frame_bytes=sum(r['frame_bytes'] for r in s['rounds']),pass_equivalence=bool(max(diff,model_diff,scale_diff,label_diff,donor_rmse_diff)<=TOL))
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--dataset',choices=v.FOLDS,required=True); ap.add_argument('--phase',choices=['freeze','test'],required=True); ap.add_argument('--reference-dir',type=Path,required=True); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--dataset-dir',type=Path); ap.add_argument('--plan-sha256'); ap.add_argument('--full',action='store_true'); ap.add_argument('--timeout',type=float,default=90); a=ap.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v12d_plan.json'; current=freeze(a.dataset,a.reference_dir,a.full)
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        v.atomic(pp,current); print('FROZEN',pp,'SHA256:',v.sha(pp),'fits:',len(current['fits'])); return
    if not a.dataset_dir or not a.plan_sha256 or v.sha(pp)!=a.plan_sha256 or v.read(pp)!=current: raise ValueError('Frozen plan mismatch')
    if sys.platform!='linux' or not shutil.which('bwrap'): raise RuntimeError('Linux + Bubblewrap required; no non-isolated fallback')
    st=v.load_do(a.dataset_dir) if a.dataset=='do' else v.load_bdg(a.dataset_dir); cov=v.coverage(st,a.dataset,v.plan(a.dataset)['sites']);
    if cov!=v.read(a.reference_dir/'coverage.json'): raise ValueError('Coverage differs from V12C')
    ck=out/'checkpoints'; ck.mkdir(exist_ok=True); results=[]
    for j,fit in enumerate(current['fits']):
        info=fit['info']; cp=ck/f"fold{info['fold']}_{info['target']}_seed{fit['seed']}.json"
        if cp.exists():
            r=v.read(cp)
            if r['plan_sha256']!=v.sha(pp): raise ValueError('Stale checkpoint')
        else:
            r=compare(st,a.dataset,fit,a.reference_dir,a.timeout); r['plan_sha256']=v.sha(pp); v.atomic(cp,r)
        results.append(r); print(f"{j+1}/{len(current['fits'])} {r['target']} fold {r['fold']} seed {r['seed']}: equivalence={r['pass_equivalence']} delta={r['secure_max_rmse_delta']:.3g}",flush=True)
    v.atomic(out/'v12d_results.json',dict(plan_sha256=v.sha(pp),fits=results,all_equivalent=all(r['pass_equivalence'] for r in results)))
    cols=['fold','target','seed','pass_equivalence','plain_replay_max_rmse_delta','secure_max_rmse_delta','max_round_parameter_delta','max_scaler_delta','label_mean_delta','donor_rmse_delta','frame_bytes','plain_compute_wall_sec']; v.write_csv(out/'v12d_summary.csv',[{**{k:r[k] for k in cols},'rounds':r['config']['rounds'],'secure_wall_sec':r['secure']['secure_wall_sec'],'provision_wall_sec':r['secure']['provision_wall_sec']} for r in results]); print('SAVED',out,'all equivalent:',all(r['pass_equivalence'] for r in results))
if __name__=='__main__': main()
