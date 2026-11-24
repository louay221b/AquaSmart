"""Start 15 site services and one mTLS coordinator in separate Linux bwrap namespaces."""
import argparse
from pathlib import Path
import os
import secrets
import selectors
import shutil
import subprocess
import sys
import tempfile
import time

from bdg2_settings import BASE, plan_for_seed, read_json, sha, VERSION
sys.path.insert(0,str(BASE/'correction_v11'))
from run_lab import stage_code, bwrap

HERE=Path(__file__).resolve().parent
SOURCES=('bdg2_roles.py','bdg2_settings.py','bdg2_learning.py','bdg2_enrollment.py')


def stage_all_code(code):
    stage_code(code)
    target=code/'correction_v11_bdg2';target.mkdir(parents=True,exist_ok=True)
    for name in SOURCES: shutil.copyfile(HERE/name,target/name)


def v11_bwrap(code,args,*mounts):
    # Reuse the exact V11 namespace policy; change only the program path.
    return bwrap(code,[f'../correction_v11_bdg2/{args[0]}',*args[1:]],*mounts)


def experiment(args,names,code,public,dirs,seed_plan):
    run_id=secrets.token_hex(16)
    timeout=args.timeout
    common=['--plan','/public/bdg2_plan.json','--seed',str(args.seed),'--run-id',run_id,
            '--ca','/public/ca.pem','--identities','/public/identities.json',
            '--cert','/credentials/tls.crt','--tls-key','/secrets/tls.pem',
            '--timeout',str(timeout),'--isolation-probe']
    def actor_command(name,command,*extras):
        _,private,request,output=dirs[name]
        return v11_bwrap(code,command,('--ro-bind',public,'/public'),
                         ('--ro-bind',private,'/secrets'),
                         ('--ro-bind',request/'tls.crt','/credentials/tls.crt'),
                         ('--bind',output,'/output'),*extras)
    jobs={};logs={}
    with tempfile.TemporaryDirectory(prefix='secfed-bdg2-logs-') as temp:
        err_path=Path(temp)/'coordinator.err'
        try:
            with err_path.open('wb') as err:
                jobs['coordinator']=subprocess.Popen(actor_command('coordinator',[
                    'bdg2_roles.py','coordinator',*common,'--port','0','--output','/output/server.json',
                ]),stdout=subprocess.PIPE,stderr=err,text=True,stdin=subprocess.DEVNULL)
            server=jobs['coordinator']
            with selectors.DefaultSelector() as selector:
                selector.register(server.stdout,selectors.EVENT_READ)
                line=server.stdout.readline() if selector.select(timeout) else ''
            if not line.startswith('READY '):
                raise RuntimeError('Coordinator did not start: '+err_path.read_text(encoding='utf-8'))
            port=line.split()[1]
            for name in names:
                if name==args.omit_site: continue
                logs[name]=Path(temp)/(name+'.log')
                with logs[name].open('wb') as log:
                    jobs[name]=subprocess.Popen(actor_command(name,[
                        'bdg2_roles.py','site',*common,'--port',port,'--site',name,
                        '--bundle','/input/site.npz', '--identity-key','/secrets/identity.pem',
                        '--personal-output','/output/personalized.json',
                    ],('--ro-bind',args.prepared/'private'/f'seed{args.seed}'/f'{name}.npz','/input/site.npz')),
                    stdout=log,stderr=log,stdin=subprocess.DEVNULL)
            server.wait(timeout=max(360,timeout*8))
            expected=dirs['coordinator'][3]/'server.json'
            if args.omit_site:
                err=err_path.read_text(encoding='utf-8')
                msg=f'TLS roster incomplete ({len(names)-1}/{len(names)})'
                if server.returncode==0 or expected.exists() or msg not in err:
                    raise RuntimeError('Missing-client fail-closed check failed: '+err)
                return {'protocol':VERSION,'seed':args.seed,'omitted_site':args.omit_site,
                        'expected_sites':len(names),'authenticated_sites':len(names)-1,
                        'aborted':True,'aggregate_emitted':False}
            if server.returncode:
                errors='\n'.join(f'{n}: {p.read_text(encoding="utf-8")}' for n,p in logs.items()
                                 if jobs[n].poll() not in (0,None))
                raise RuntimeError(err_path.read_text(encoding='utf-8')+'\n'+errors)
            evidence=read_json(expected)
            namespaces={'coordinator':[evidence['coordinator_isolation'][k]
                                      for k in ('mount_namespace','pid_namespace')]}
            for name in names:
                if jobs[name].wait(timeout=timeout):
                    raise RuntimeError(f'{name} exited abnormally:\n'+logs[name].read_text(encoding='utf-8'))
                last=logs[name].read_text(encoding='utf-8').strip().splitlines()[-1].split()
                if len(last)!=3 or last[0]!='SITE_NS':
                    raise RuntimeError('Missing namespace proof for '+name)
                namespaces[name]=last[1:]
            for i in (0,1):
                if len({v[i] for v in namespaces.values()})!=len(namespaces):
                    raise RuntimeError('Clients do not occupy distinct PID/mount namespaces')
            evidence['namespace_evidence']=namespaces
            return evidence
        finally:
            for proc in jobs.values():
                if proc.poll() is None:proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                if proc.stdout is not None:proc.stdout.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',required=True,type=Path,help='Output folder from prepare_bdg2.py')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--timeout',type=float,default=180.)
    p.add_argument('--omit-site')
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    if args.output.exists():p.error('Output already exists; use a new path')
    if not shutil.which('bwrap'):p.error('Bubblewrap is required on Linux (native Windows unsupported)')
    args.prepared=args.prepared.resolve()
    source_plan=args.prepared/'bdg2_plan.json'
    plan,run,plan_hash=plan_for_seed(source_plan,args.seed)
    names=tuple(plan['sites'])
    if args.omit_site and args.omit_site not in names:p.error('Unknown omitted site')
    for name in names:
        f=args.prepared/'private'/f'seed{args.seed}'/f'{name}.npz'
        if name != args.omit_site and (not f.is_file() or sha(f)!=run['bundle_sha256'][name]):
            p.error(f'Missing or altered private bundle: {name}')
    with tempfile.TemporaryDirectory(prefix='secfed-v11-bdg2-') as temp:
        root=Path(temp);code=root/'code';public=root/'public';inbox=root/'inbox'
        public.mkdir();inbox.mkdir()
        shutil.copyfile(source_plan,public/'bdg2_plan.json')
        stage_all_code(code)
        actors={}
        started=time.perf_counter()
        for name in ('coordinator',*names):
            actor=root/name
            private,request,output=actor/'secrets',inbox/name,actor/'output'
            for folder in (private,request,output):folder.mkdir(parents=True,mode=0o700)
            actors[name]=(actor,private,request,output)
            subprocess.run(v11_bwrap(code,[
                'bdg2_enrollment.py','enroll',name,'/secrets','/request',
            ],('--bind',private,'/secrets'),('--bind',request,'/request')),check=True)
        subprocess.run(v11_bwrap(code,[
            'bdg2_enrollment.py','issue','/public/bdg2_plan.json','/inbox','/public',
        ],('--bind',public,'/public'),('--bind',inbox,'/inbox')),check=True)
        provisioning=time.perf_counter()-started
        result=experiment(args,names,code,public,actors,run)
        result['lab_provisioning_wall_sec']=provisioning
        result['trusted_shard_preparation']='Prepared offline from globally accessible BDG2 CSVs; not confidential against preparer'
        args.output.parent.mkdir(parents=True,exist_ok=True)
        # no overwrite
        from settings import write_json
        write_json(args.output,result)
    print('Saved:',args.output)

if __name__=='__main__':main()
