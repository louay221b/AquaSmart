"""Paired distributed aggregation benchmark, reusing V12D enrollment and V11 transport."""
import argparse,csv,hashlib,json,os,platform,secrets,selectors,shutil,subprocess,sys,tempfile,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; TWIN=ROOT/'SecFed_Digital_Twin_code'; D=ROOT/'correction_v12d'
sys.path.insert(0,str(TWIN/'correction_v11')); import run_lab as lab
FAULTS={'signature':'Invalid authenticated client signature','replay':'Update belongs to another session or roster','dimension':'Invalid masked modular vector','residue':'Invalid masked modular vector','identity':'upload does not match the mTLS identity','dropout':None}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    p=Path(p); t=p.with_suffix('.tmp'); t.write_text(json.dumps(x,indent=2,allow_nan=False)); t.replace(p)
def read(p): return json.loads(Path(p).read_text())
def plan(quick=False):
    configs=sorted(set([(k,64,0) for k in (3,5,7,10,15,20)]+[(7,d,0) for d in (7,8,64,256,1024,2048)]+[(7,64,l) for l in (5,20,50)]))
    if quick: configs=[(3,7,0),(7,64,5)]
    files=[HERE/'run_v12e.py',HERE/'bench_worker.py',D/'enrollment_v12d.py']+[TWIN/folder/f for folder,fs in lab.FILES.items() for f in fs]
    cases=[]
    for k,d,l in configs:
        for seed in range(1 if quick else 5):
            for mode in (('plain','secure') if seed%2==0 else ('secure','plain')): cases.append(dict(k=k,dimension=d,delay_ms=l,seed=seed,mode=mode,rounds=3 if quick else 20,fault=''))
    for f in FAULTS: cases.append(dict(k=3,dimension=8,delay_ms=0,seed=0,mode='secure',rounds=3,fault=f))
    return dict(protocol='v12e-aggregation-benchmark-1',quick=quick,tolerance=1e-5,case_list=cases,hashes={p.relative_to(ROOT).as_posix():sha(p) for p in files},delay='Artificial sleep before each client upload/announcement; not RTT or WAN simulation',baseline='Signed clear vectors over same persistent mTLS and isolated processes; no masking',scope='Synthetic aggregation only; no model training; trusted host/preparer; fixed roster')
def run_case(case,isolated=True,timeout=30):
    with tempfile.TemporaryDirectory(prefix='secfed-v12e-') as tmp:
        root=Path(tmp); public=root/'public'; public.mkdir(); inbox=root/'inbox'; inbox.mkdir(); code=root/'code'; code.mkdir()
        for folder,files in lab.FILES.items():
            dst=code/folder; dst.mkdir(parents=True,exist_ok=True)
            for f in files: shutil.copyfile(TWIN/folder/f,dst/f)
        for f in (HERE/'bench_worker.py',D/'enrollment_v12d.py'): shutil.copyfile(f,code/'correction_v11'/f.name)
        names=[f'client{i:02d}' for i in range(case['k'])]; write(public/'plan.json',dict(case,names=names)); write(public/'enroll.json',dict(protocol='secfed-v11-aqua-fixed-roster',sites={n:{'train':1,'test':1} for n in names},runs=[{'seed':0}]))
        def cmd(args,*mounts):
            if isolated: return lab.bwrap(code,args,*mounts)
            mapping={dst:str(src) for _,src,dst in mounts}
            def tr(x):
                for dest,src in sorted(mapping.items(),key=lambda z:-len(z[0])):
                    if x==dest or x.startswith(dest+'/'): return src+x[len(dest):]
                return x
            return [sys.executable,str(code/'correction_v11'/args[0]),*[tr(x) for x in args[1:] if x!='--isolated']]
        dirs={}; jobs={}; logs={}; vectors=[]; t=time.perf_counter()
        for idx,n in enumerate(['coordinator',*names]):
            actor=root/n; priv=actor/'secrets'; out=actor/'out'; req=inbox/n
            for a in (priv,out,req): a.mkdir(parents=True,mode=0o700)
            dirs[n]=(priv,out,req)
            subprocess.run(cmd(['enrollment_v12d.py','enroll',n,'/secrets','/request'],('--bind',priv,'/secrets'),('--bind',req,'/request')),check=True,timeout=timeout)
            if idx:
                a=np.array([np.random.default_rng(np.random.SeedSequence([case['seed'],idx-1,i])).uniform(-1.,1.,case['dimension']) for i in range(case['rounds'])]); vectors.append(a); np.save(actor/'vectors.npy',a,allow_pickle=False)
        subprocess.run(cmd(['enrollment_v12d.py','issue','/public/enroll.json','/inbox','/public'],('--bind',public,'/public'),('--bind',inbox,'/inbox')),check=True,timeout=timeout)
        provision=time.perf_counter()-t; runid=secrets.token_hex(16); common=['--plan','/public/plan.json','--run-id',runid,'--ca','/public/ca.pem','--identities','/public/identities.json','--cert','/credentials/tls.crt','--tls-key','/secrets/tls.pem','--timeout',str(timeout),'--isolated']
        def launch(n,args,*extra):
            priv,out,req=dirs[n]; log=root/(n+'.log'); logs[n]=log
            with log.open('wb') as f: return subprocess.Popen(cmd(['bench_worker.py',*args,*common,'--output','/output/result.json'],('--ro-bind',public,'/public'),('--ro-bind',priv,'/secrets'),('--ro-bind',req/'tls.crt','/credentials/tls.crt'),('--bind',out,'/output'),*extra),stdout=subprocess.PIPE if n=='coordinator' else f,stderr=f,text=True,stdin=subprocess.DEVNULL)
        try:
            t=time.perf_counter(); jobs['coordinator']=launch('coordinator',['coordinator','--port','0']); srv=jobs['coordinator']
            with selectors.DefaultSelector() as sel:
                sel.register(srv.stdout,selectors.EVENT_READ); line=srv.stdout.readline() if sel.select(timeout) else ''
            if not line.startswith('READY '): raise RuntimeError('Server not ready: '+logs['coordinator'].read_text())
            port=line.split()[1]
            for n in names: jobs[n]=launch(n,['donor','--port',port,'--site',n,'--input','/input/vectors.npy','--identity-key','/secrets/identity.pem'],('--ro-bind',root/n/'vectors.npy','/input/vectors.npy'))
            for n,j in jobs.items():
                if j.wait(timeout=timeout*(case['rounds']+1))!=0: raise RuntimeError(f'{n} failed: '+logs[n].read_text())
            wall=time.perf_counter()-t; results={n:read(dirs[n][1]/'result.json') for n in jobs}; s=results['coordinator']; ns={n:r['namespace'] for n,r in results.items()}; separation=all(len({v[i] for v in ns.values()})==len(ns) for i in (0,1))
            if isolated and not separation: raise RuntimeError('Isolation check failed')
            completed=len(s['records']); expected=np.sum(vectors,axis=0)[:completed]; delta=float(np.max(np.abs(np.array(s['sums'])-expected))) if completed else None
            if case['fault']:
                f=s['failure']; msg=FAULTS[case['fault']]; reason=bool(f and (msg in f['message'] if msg else (f['type'] in ('EOFError','TimeoutError','SSLEOFError','ConnectionResetError','BrokenPipeError','OSError') or 'closed' in f['message'].lower() or 'eof' in f['message'].lower())))
                passed=bool(reason and completed==1 and f['round']==1 and all(results[n]['completed']==1 for n in names) and delta is not None and delta<=1e-5)
            else: passed=bool(not s['failure'] and completed==case['rounds'] and all(results[n]['completed']==completed for n in names) and delta is not None and delta<=1e-5)
            passed=passed and s['tls']==['TLSv1.3'] and (separation or not isolated)
            return dict(case=case,passed=passed,isolated=isolated,namespace_separation=separation,namespaces=ns,run_id=runid,tls=s['tls'],provision_sec=provision,wall_sec=wall,completed_rounds=completed,max_abs_sum_delta=delta,failure=s['failure'],round_records=s['records'],actor_resources={n:r['resources'] for n,r in results.items()},client_status={n:{k:r[k] for k in ('completed','error')} for n,r in results.items() if n!='coordinator'})
        finally:
            for j in jobs.values():
                if j.poll() is None: j.kill()
                j.wait()
                if j.stdout: j.stdout.close()
def summarize(results,out):
    rows=[]
    for r in results:
        c=r['case']; rr=r['round_records']; a=r['actor_resources']; clients=[v for n,v in a.items() if n!='coordinator']; cpu=lambda v:v['cpu_user_sec']+v['cpu_system_sec']; rows.append(dict(**c,passed=r['passed'],completed=r['completed_rounds'],max_delta=r['max_abs_sum_delta'],provision_sec=r['provision_sec'],wall_sec=r['wall_sec'],mean_round_ms=1000*np.mean([x['wall_sec'] for x in rr]) if rr else None,mean_frame_bytes=np.mean([x['frame_bytes'] for x in rr]) if rr else None,server_cpu_sec=cpu(a['coordinator']),client_cpu_mean_sec=np.mean([cpu(v) for v in clients]),server_peak_rss_kib=a['coordinator']['peak_rss_kib'],client_peak_rss_max_kib=max(v['peak_rss_kib'] for v in clients),failure_type=(r['failure'] or {}).get('type'),failure_message=(r['failure'] or {}).get('message')))
    if rows:
        with (out/'v12e_summary.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--phase',choices=['freeze','test'],required=True); ap.add_argument('--output-dir',type=Path,required=True); ap.add_argument('--plan-sha256'); ap.add_argument('--quick',action='store_true'); a=ap.parse_args(); out=a.output_dir; out.mkdir(parents=True,exist_ok=True); pp=out/'v12e_plan.json'; p=plan(a.quick)
    if a.phase=='freeze':
        if pp.exists(): raise FileExistsError(pp)
        write(pp,p); print('FROZEN',pp,'SHA256:',sha(pp),'cases:',len(p['case_list'])); return
    if not a.plan_sha256 or sha(pp)!=a.plan_sha256 or read(pp)!=p: raise ValueError('Frozen plan mismatch')
    if sys.platform!='linux' or not shutil.which('bwrap'): raise RuntimeError('Linux + Bubblewrap required')
    import cryptography,ssl
    env=dict(python=sys.version,numpy=np.__version__,cryptography=cryptography.__version__,openssl=ssl.OPENSSL_VERSION,kernel=platform.release(),machine=platform.machine(),cpu_count=os.cpu_count(),bubblewrap=subprocess.check_output(['bwrap','--version'],text=True).strip())
    ep=out/'environment.json'
    if ep.exists() and read(ep)!=env: raise ValueError('Environment changed; use separate output directory')
    write(ep,env); ck=out/'checkpoints'; ck.mkdir(exist_ok=True); results=[]
    for i,c in enumerate(p['case_list']):
        cp=ck/f'{i:04d}.json'
        if cp.exists():
            r=read(cp)
            if r['plan_sha256']!=sha(pp) or r['case']!=c or not r['isolated']: raise ValueError('Stale checkpoint')
        else: r=run_case(c); r['plan_sha256']=sha(pp); write(cp,r)
        results.append(r); print(f'{i+1}/{len(p["case_list"])} {c} pass={r["passed"]} delta={r["max_abs_sum_delta"]}',flush=True)
    write(out/'v12e_results.json',dict(plan_sha256=sha(pp),all_passed=all(r['passed'] for r in results),results=results)); summarize(results,out); print('SAVED',out,'all passed:',all(r['passed'] for r in results)); return 0 if all(r['passed'] for r in results) else 1
if __name__=='__main__': sys.exit(main())
