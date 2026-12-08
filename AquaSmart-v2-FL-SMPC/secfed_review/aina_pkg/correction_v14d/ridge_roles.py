"""V12D worker: independent donor/coordinator, original V11 signed masked transport."""
import argparse, hashlib, json, os, socket, sys, time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives import serialization
from roles import Peer,enroll_connections,sum_at_coordinator,sum_at_client,isolation_probe
from settings import SecureClient,SecureServer,_server_tls_context,_client_tls_context,write_json,SCALE
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'SecFed_Digital_Twin_code'/'sims'))
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'sims'))
import rcore as core
from ridge_math import statistics, solve_stats
STAT_SCALE=10**12

def scaler_from(mean,var):
    sd=np.sqrt(np.maximum(var,0)); return mean,np.where(sd<1e-8,1.,sd)

def local_round(x,y,w,c,rng,name,counts):
    update=None
    for peer,n in counts.items():
        if peer==name: update=core.local_train(x,y,w,c['alpha'],rng,epochs=c['epochs'],lr=c['lr'])
        else:
            for _ in range(c['epochs']): rng.permutation(n)
    return update*(len(y)/sum(counts.values()))

def coordinator(a,p,keys,session):
    d=p['dimension']; c=p['config']; probe=isolation_probe() if a.isolated else None
    if a.isolated:
        for path in ('/input/train.npy','/input/target.npz','/secrets/identity.pem','/reference','/workspace'):
            if Path(path).exists(): raise RuntimeError('Unexpected coordinator access '+path)
            if path not in probe['unreadable_paths']: probe['unreadable_paths'].append(path)
    ctx=_server_tls_context(a.ca,a.cert,a.tls_key)
    with ExitStack() as s:
        ls=s.enter_context(socket.create_server(('127.0.0.1',a.port))); ls.settimeout(a.timeout)
        print('READY',ls.getsockname()[1],flush=True); t=time.perf_counter()
        peers=enroll_connections(ls,ctx,tuple(keys),s,a.timeout); conn=time.perf_counter()-t
        rec=[]
        def agg(label,dim,scale):
            v,r=sum_at_coordinator(peers,SecureServer(keys,dim,scale=scale),session(label)); rec.append(dict(phase=label,**r)); return v
        means=agg('means',d+1,STAT_SCALE); var=agg('variance',d,STAT_SCALE); stats=agg('ridge_stats',(d+1)*(d+2)//2+d+1,STAT_SCALE)
        model,condition=solve_stats(stats,d+1,c['alpha'])
        mse=agg('donor_mse',1,STAT_SCALE)[0]
        if mse<0: raise ValueError('Invalid donor MSE')
        mu,sd=scaler_from(means[:-1],var)
        write_json(a.output,dict(model=model.tolist(),condition=condition,mean=mu.tolist(),sd=sd.tolist(),label_mean=float(means[-1]),donor_rmse=float(np.sqrt(mse)),rounds=rec,connection_wall_sec=conn,tls_versions=sorted({v.sock.version() for v in peers.values()}),isolation=probe))

def donor(a,p,keys,session):
    d=p['dimension']; c=p['config']; counts=p['counts']; N=sum(counts.values()); rows=np.load(a.input,allow_pickle=False)
    if rows.shape!=(counts[a.site],d+1) or not np.isfinite(rows).all(): raise ValueError('Bad donor input')
    key=serialization.load_pem_private_key(Path(a.identity_key).read_bytes(),password=None); client=SecureClient(a.site,signing_key=key)
    if client.identity_public_key!=keys[a.site]: raise ValueError('Identity mismatch')
    ctx=_client_tls_context(a.ca,a.cert,a.tls_key)
    with socket.create_connection(('127.0.0.1',a.port),timeout=a.timeout) as raw,ctx.wrap_socket(raw,server_hostname='localhost') as sock:
        peer=Peer(sock)
        def agg(label,vec,dim,scale): return sum_at_client(peer,client,keys,vec,session(label),dim,scale)
        means=agg('means',rows.sum(0)/N,d+1,STAT_SCALE); x=rows[:,:-1]; y=rows[:,-1]; mu=means[:-1]
        var=agg('variance',np.square(x-mu).sum(0)/N,d,STAT_SCALE); mu,sd=scaler_from(mu,var); x=(x-mu)/sd
        stats=agg('ridge_stats',statistics(x,y,N),(d+1)*(d+2)//2+d+1,STAT_SCALE)
        w,_=solve_stats(stats,d+1,c['alpha'])
        agg('donor_mse',np.array([np.square(core.pred(w,x)-y).sum()/N]),1,STAT_SCALE)
    if a.isolated: print('SITE_NS',os.readlink('/proc/self/ns/mnt'),os.readlink('/proc/self/ns/pid'),flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('role',choices=['coordinator','donor']); ap.add_argument('--plan',required=True); ap.add_argument('--run-id',required=True); ap.add_argument('--port',type=int,required=True); ap.add_argument('--timeout',type=float,default=90)
    for k in ('ca','cert','tls-key','identities','site','input','identity-key','output'): ap.add_argument('--'+k)
    ap.add_argument('--isolated',action='store_true'); a=ap.parse_args(); raw=Path(a.plan).read_bytes(); p=json.loads(raw); keys={k:bytes.fromhex(v) for k,v in json.loads(Path(a.identities).read_text()).items()}; keys={k:keys[k] for k in p['counts']}
    session=lambda phase:f"secfed-v14d:{a.run_id}:{hashlib.sha256(raw).hexdigest()}:{phase}"
    (coordinator if a.role=='coordinator' else donor)(a,p,keys,session)
if __name__=='__main__': main()
