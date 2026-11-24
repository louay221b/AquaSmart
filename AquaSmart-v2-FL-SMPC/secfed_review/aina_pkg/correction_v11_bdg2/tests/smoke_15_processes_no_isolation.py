"""Lab-only mTLS test over processes WITHOUT namespace isolation (not publication evidence)."""
import json,os,sys,time,subprocess,tempfile,hashlib,selectors
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
if os.name == 'nt':
 raise SystemExit('This synthetic socket smoke test runs on Linux; use the unit tests on Windows.')
manifest=json.loads((base/'references/v6_bdg2_manifest.json').read_text())
names=sorted(manifest['audit']['eligible_for_training'])
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def cmd(script,*args):return [sys.executable,str(base/script),*map(str,args)]
with tempfile.TemporaryDirectory() as t:
 p=Path(t);site_dir=p/'sites';site_dir.mkdir();inbox=p/'inbox';inbox.mkdir();public=p/'public';public.mkdir();run={'seed':0,'global_config':{'alpha':0.001,'lr':0.03,'epochs':1,'rounds':1},'sgd_config':{'alpha':0.001,'lr':0.01,'epochs':1},'bundle_sha256':{}}
 sites={};rng=np.random.default_rng(133)
 for name in names:
  tr=np.c_[rng.normal(size=(30,7)),rng.normal(size=30)];Xt=rng.normal(size=(45,7));yt=rng.normal(size=45);z=np.c_[Xt,np.ones(len(Xt)),yt];M=z.T@z
  file=site_dir/f'{name}.npz';np.savez_compressed(file,train=tr,test_moments=M)
  run['bundle_sha256'][name]=hashlib.sha256(file.read_bytes()).hexdigest();sites[name]={'train':30,'test':45}
 plan={'protocol':'secfed-v11-bdg2-independent-v1','dimension':7,'sites':sites,'runs':[run]};(public/'bdg2_plan.json').write_text(json.dumps(plan))
 for name in ['coordinator',*names]:
  sec=p/name/'secrets';sec.mkdir(parents=True);request=inbox/name;request.mkdir()
  subprocess.run(cmd('bdg2_enrollment.py','enroll',name,sec,request),env=env,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 subprocess.run(cmd('bdg2_enrollment.py','issue',public/'bdg2_plan.json',inbox,public),env=env,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 runid='synthetic-test-run'
 def common(name):return ['--plan',public/'bdg2_plan.json','--seed','0','--run-id',runid,'--ca',public/'ca.pem','--identities',public/'identities.json','--cert',inbox/name/'tls.crt','--tls-key',p/name/'secrets/tls.pem','--timeout','90']
 server=subprocess.Popen(cmd('bdg2_roles.py','coordinator',*common('coordinator'),'--port','0','--output',p/'server.json'),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 sel=selectors.DefaultSelector();sel.register(server.stdout,selectors.EVENT_READ)
 if not sel.select(60):
  server.terminate();raise RuntimeError('server timed out')
 ready=server.stdout.readline().strip();assert ready.startswith('READY '),ready
 port=ready.split()[1]
 clients=[]
 for name in names:
  c=subprocess.Popen(cmd('bdg2_roles.py','site',*common(name),'--port',port,'--site',name,'--bundle',site_dir/f'{name}.npz','--identity-key',p/name/'secrets/identity.pem'),env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
  clients.append((name,c))
 try:
  stdout,stderr=server.communicate(timeout=150)
  if server.returncode:
   print('SERVER FAIL\n',stderr)
   for nm,cp in clients:
    if cp.poll() is not None:
     out,e=cp.communicate(timeout=10);print(nm,'CLIENT FAILED:', e[:2500])
  assert server.returncode==0
  failures=[]
  for name,c in clients:
   out,err=c.communicate(timeout=90)
   if c.returncode:failures.append((name,err))
  assert not failures,failures
  result=json.loads((p/'server.json').read_text())
  assert len(result['rounds'])==1 and result['rounds'][0]['n_masked_uploads']==15
  print('NETWORK_SYNTHETIC_MTLS_OK:',result['test_scores'])
  import shutil
  sys.path.insert(0,str(base))
  from bdg2_learning import r,normalize_train,personalize,test_contribution,decode_metrics
  from bdg2_settings import plan_for_seed
  from verify_bdg2 import evaluate
  dest=p/'private'/'seed0';dest.mkdir(parents=True)
  for nm in names:shutil.copy2(site_dir/f'{nm}.npz',dest/f'{nm}.npz')
  pooled=np.vstack([np.load(dest/f'{n}.npz')['train'][:,:7] for n in names])
  scaler=pooled.mean(0),np.where(pooled.std(0)<1e-8,1.,pooled.std(0))
  trainings={n:normalize_train(np.load(dest/f'{n}.npz')['train'],scaler) for n in names}
  old=r.P;r.P=8
  try:
   plain=r.fedavg({n:(v,v) for n,v in trainings.items()},names,0.001,0,T=1,lr=0.03,epochs=1,track=True)
  finally:r.P=old
  moments={n:np.load(dest/f'{n}.npz')['test_moments'] for n in names}
  vec=sum(test_contribution(moments[n],plain['w'],personalize(trainings[n],n,tuple(names),plain['w'],run),scaler,15,15*45) for n in names)
  scores=decode_metrics(vec)
  reference={'runs':[{'seed':0,'test':{'fedavg':scores['global'],'personalized_sgd':scores['personalized']}}]}
  ph=hashlib.sha256((public/'bdg2_plan.json').read_bytes()).hexdigest()
  verified=evaluate(result,plan,run,ph,p,reference)
  assert verified['max_plaintext_reference_metric_difference']<1e-8
  print('REPLAY_SYNTHETIC_OK: max_error=',verified['max_secure_sum_step_error_inf'])

 finally:
  for _,c in clients:
   if c.poll() is None:c.kill();c.wait()
  if server.poll() is None:server.kill();server.wait()
