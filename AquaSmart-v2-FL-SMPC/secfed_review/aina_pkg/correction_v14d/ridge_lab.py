"""V12D orchestration, with only the worker and target evaluator replaced."""
import sys, shutil, tempfile, secrets, time, subprocess, selectors
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'correction_v12d'))
import run_v12d as d
v=d.v
from ridge_target import evaluate_ridge
def run_lab(p,rows,prefix,m,timeout,isolated=True):
    # isolated=False only exposed for synthetic integration tests, never CLI.
    with tempfile.TemporaryDirectory(prefix='secfed-v14d-') as tmp:
        root=Path(tmp); public=root/'public'; public.mkdir(); code=root/'code'; d.stage(code); shutil.copyfile(HERE/"ridge_roles.py",code/"correction_v11/secure_roles.py"); shutil.copyfile(HERE/"ridge_math.py",code/"correction_v11/ridge_math.py"); shutil.copyfile(HERE/"ridge_target.py",code/"correction_v11/target_eval.py"); inbox=root/'inbox'; inbox.mkdir(); dirs={}; jobs={}; logs={}
        v.atomic(public/'plan.json',p)
        # Reuse V11 offline enrollment format solely for certificate issuance.
        v.atomic(public/'enroll.json',dict(protocol='secfed-v11-aqua-fixed-roster',sites={n:{'train':k,'test':1} for n,k in p['counts'].items()},runs=[{'seed':0}]))
        def cmd(args,*mounts):
            if isolated: return d.lab.bwrap(code,args,*mounts)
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
                g=(np.array(s['model']),(np.array(s['mean']),np.array(s['sd'])),s['label_mean'],s['donor_rmse']); scored=evaluate_ridge(prefix,m,g,p)
            s.update(run_id=runid,provision_wall_sec=provision,secure_wall_sec=wall,isolated=isolated,target_scores=scored)
            return s
        finally:
            for job in jobs.values():
                if job.poll() is None: job.kill()
                job.wait()
                if job.stdout: job.stdout.close()
