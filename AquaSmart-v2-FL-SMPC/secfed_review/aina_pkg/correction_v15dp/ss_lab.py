import sys, shutil, tempfile, secrets, time, subprocess, selectors, json, os
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'stack/correction_v11'))
import run_lab as lab
from ss_eval import evaluate
from ns_guard import verify_namespaces
from budget_guard import policy_for
def write(p,o): p.write_text(json.dumps(o,allow_nan=False))
def read(p): return json.loads(p.read_text())
def run_lab(p,rows,prefix,m,timeout,isolated=True,state_dir=None,release_id=None,ledger_root=None):
    # isolated=False only exposed for synthetic integration tests, never CLI.
    if state_dir is None or not release_id or ledger_root is None: raise ValueError('Persistent state and release ID required')
    state_dir=Path(state_dir).resolve(); state_dir.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(prefix='secfed-v15c-') as tmp:
        root=Path(tmp); public=root/'public'; public.mkdir(); code=root/'code'; shutil.copytree(HERE/"stack",code); shutil.copyfile(HERE/"ss_roles.py",code/"correction_v11/secure_roles.py"); shutil.copyfile(HERE/"ss_math.py",code/"correction_v11/ss_math.py"); shutil.copyfile(HERE/"ss_eval.py",code/"correction_v11/ss_eval.py"); shutil.copyfile(HERE/"ss_target.py",code/"correction_v11/target_eval.py"); inbox=root/'inbox'; inbox.mkdir(); dirs={}; jobs={}; logs={}
        shutil.copyfile(HERE/'ns_guard.py',code/'correction_v11/ns_guard.py')
        shutil.copyfile(HERE/'budget_guard.py',code/'correction_v11/budget_guard.py'); shutil.copyfile(HERE/'dp_math.py',code/'correction_v11/dp_math.py')
        write(public/'plan.json',p)
        write(state_dir/'plan.json',p)
        # Reuse V11 offline enrollment format solely for certificate issuance.
        write(public/'enroll.json',dict(protocol='secfed-v11-aqua-fixed-roster',sites={n:{'train':k,'test':1} for n,k in p['counts'].items()},runs=[{'seed':0}]))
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
            if n!='coordinator':
                np.save(actor/'train.npy',rows[n],allow_pickle=False)
                st=state_dir/n; st.mkdir(mode=0o700); write(st/'policy.json',policy_for(public/'plan.json',actor/'train.npy',n,release_id))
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
            for n in names:
                st=state_dir/n
                jobs[n]=launch(n,['donor','--port',port,'--site',n,'--input','/input/train.npy','--identity-key','/secrets/identity.pem','--policy','/policy/policy.json','--ledger','/ledger/ledger.sqlite','--release-id',release_id],('--ro-bind',root/n/'train.npy','/input/train.npy'),('--ro-bind',st/'policy.json','/policy/policy.json'),('--bind',Path(ledger_root)/n,'/ledger'))
            server_path=dirs['coordinator'][1]/'server.json'
            def check_live():
                for role,job in jobs.items():
                    if job.poll() is not None:
                        raise RuntimeError(f'Actor {role} exited before namespace verification (rc={job.returncode}): '+logs[role].read_text())
            def await_ready(predicate, seconds, description):
                deadline=time.monotonic()+seconds
                while True:
                    check_live()
                    if predicate(): return
                    if time.monotonic()>=deadline: raise TimeoutError(description)
                    time.sleep(.02)
            def evidence_line(path, tag):
                for line in path.read_text().splitlines():
                    fields=line.split()
                    if len(fields)==3 and fields[0]==tag: return fields[1:]
                return None
            if isolated:
                # Every actor remains alive behind a read-only public release gate.
                # No namespace inode can be recycled between these observations.
                await_ready(lambda: 'COORD_READY_FOR_NS_CHECK' in logs['coordinator'].read_text().splitlines() and all(evidence_line(logs[n],'SITE_NS') for n in names), timeout*(p['config']['rounds']+2), 'Training actors did not reach verification gate')
                wall=time.perf_counter()-t
                s=read(server_path)
                ns={'coordinator':[s['isolation'][k] for k in ('mount_namespace','pid_namespace')]}
                for n in names: ns[n]=evidence_line(logs[n],'SITE_NS')
                target=root/'target_input.npz'; np.savez(target,prefix=prefix,moment=m['all']); out=root/'target_output'; out.mkdir()
                logs['target']=root/'target.log'
                with logs['target'].open('wb') as f:
                    jobs['target']=subprocess.Popen(cmd(['target_eval.py'],('--ro-bind',public,'/public'),('--ro-bind',server_path,'/aggregate/server.json'),('--ro-bind',target,'/input/target.npz'),('--bind',out,'/output')),stdout=f,stderr=f,stdin=subprocess.DEVNULL)
                await_ready(lambda: evidence_line(logs['target'],'TARGET_NS') is not None, timeout, 'Target did not reach verification gate')
                ns['target']=evidence_line(logs['target'],'TARGET_NS')
                host=[os.readlink('/proc/self/ns/'+k) for k in ('mnt','pid')]
                check_live()
                verify_namespaces(ns,names,host)
                check_live()
                scored=read(out/'target.json'); s['namespace_evidence']=ns
                s['namespace_verification']={'all_actors_live':True,'host_namespaces':host,'actors':len(ns),'gate':'read-only public mount'}
                (public/'namespace_verified').touch(exist_ok=False)
            for n,job in jobs.items():
                if job.wait(timeout=timeout*(p['config']['rounds']+4))!=0: raise RuntimeError('Worker failed '+n+': '+ '\n'.join(k+': '+p.read_text() for k,p in logs.items()))
            if not isolated:
                wall=time.perf_counter()-t; s=read(server_path); scored=evaluate(m['all'],s,p)
            s.update(run_id=runid,provision_wall_sec=provision,secure_wall_sec=wall,isolated=isolated,target_scores=scored)
            return s
        finally:
            for job in jobs.values():
                if job.poll() is None: job.kill()
                job.wait()
                if job.stdout: job.stdout.close()
