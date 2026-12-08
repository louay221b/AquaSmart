"""V12E aggregation-only worker; V11 transport and V12D enrollment unchanged."""
import argparse, hashlib, json, os, resource, socket, time
from contextlib import ExitStack
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives import serialization
from roles import Peer, enroll_connections, collect, sum_at_coordinator, isolation_probe
from settings import SecureClient, SecureServer, SecureAggregationError, SCALE, _server_tls_context, _client_tls_context, write_json
from fl_smpc.secure_aggregation import canonical, _verify_signature

DOMAIN=b'SecFed:V12E:signed-clear:'
def stats():
    r=resource.getrusage(resource.RUSAGE_SELF)
    return dict(cpu_user_sec=r.ru_utime,cpu_system_sec=r.ru_stime,peak_rss_kib=r.ru_maxrss)
def ns(): return [os.readlink('/proc/self/ns/mnt'),os.readlink('/proc/self/ns/pid')]
def vector(seed,index,round_id,d):
    return np.random.default_rng(np.random.SeedSequence([seed,index,round_id])).uniform(-1.,1.,d)
def plain_sum(peers,keys,session,d):
    start=time.perf_counter(); before=sum(p.sent_bytes+p.received_bytes for p in peers.values())
    packets=collect(peers,'clear',{'client','round','values','signature'}); vals=[]
    for packet in packets:
        body={k:packet[k] for k in ('client','round','values')}
        if body['round']!=session: raise SecureAggregationError('Wrong clear session')
        _verify_signature(keys[body['client']],DOMAIN,body,packet['signature'])
        v=np.asarray(body['values'],dtype=float)
        if v.shape!=(d,) or not np.isfinite(v).all() or np.max(np.abs(v))>10000: raise SecureAggregationError('Invalid clear vector')
        vals.append(v)
    result=np.sum(vals,axis=0)
    for p in peers.values(): p.send({'kind':'aggregate','sum':result.tolist()})
    return result,dict(frame_bytes=sum(p.sent_bytes+p.received_bytes for p in peers.values())-before,wall_sec=time.perf_counter()-start)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('role',choices=['coordinator','donor']); ap.add_argument('--port',type=int,required=True); ap.add_argument('--timeout',type=float,required=True)
    for k in ('plan','run-id','ca','cert','tls-key','identities','output','site','identity-key','input'): ap.add_argument('--'+k)
    ap.add_argument('--isolated',action='store_true'); a=ap.parse_args(); raw=Path(a.plan).read_bytes(); p=json.loads(raw); names=p['names']; d=p['dimension']; keys0=json.loads(Path(a.identities).read_text()); keys={k:bytes.fromhex(keys0[k]) for k in names}; sess=lambda i:f"secfed-v12e:{a.run_id}:{hashlib.sha256(raw).hexdigest()}:{i}"
    if a.role=='coordinator':
        if a.isolated: isolation_probe(); assert not Path('/input/vectors.npy').exists()
        ctx=_server_tls_context(a.ca,a.cert,a.tls_key); records=[]; sums=[]; failed=None; tls=[]
        with ExitStack() as st:
            ls=st.enter_context(socket.create_server(('127.0.0.1',a.port))); ls.settimeout(a.timeout); print('READY',ls.getsockname()[1],flush=True)
            peers=enroll_connections(ls,ctx,tuple(keys),st,a.timeout); tls=sorted({x.sock.version() for x in peers.values()}); server=SecureServer(keys,d,scale=SCALE) if p['mode']=='secure' else None
            try:
                for i in range(p['rounds']):
                    result,r=sum_at_coordinator(peers,server,sess(i)) if server else plain_sum(peers,keys,sess(i),d)
                    records.append(r); sums.append(result.tolist())
            except (SecureAggregationError, OSError, EOFError, ValueError) as e:
                if not p['fault']: raise
                failed={'type':type(e).__name__,'message':str(e),'round':len(records)}
        write_json(a.output,dict(records=records,sums=sums,failure=failed,tls=tls,namespace=ns(),resources=stats())); return
    key=serialization.load_pem_private_key(Path(a.identity_key).read_bytes(),password=None); client=SecureClient(a.site,signing_key=key); assert client.identity_public_key==keys[a.site]
    ctx=_client_tls_context(a.ca,a.cert,a.tls_key); vs=np.load(a.input,allow_pickle=False); assert vs.shape==(p['rounds'],d); attacker=a.site==names[0]; saved=None; completed=0; error=None
    try:
        with socket.create_connection(('127.0.0.1',a.port),timeout=a.timeout) as rawsock,ctx.wrap_socket(rawsock,server_hostname='localhost') as sock:
            peer=Peer(sock)
            def send(msg):
                if p['delay_ms']: time.sleep(p['delay_ms']/1000)
                peer.send(msg)
            for i,v in enumerate(vs):
                if p['mode']=='secure':
                    send({'kind':'announce','packet':client.start_round(sess(i))}); roster=peer.receive('roster','announcements'); packet=client.mask_update(v,roster,keys,tuple(keys),d,SCALE)
                    if attacker and i==1:
                        fault=p['fault']
                        if fault=='dropout': break
                        if fault=='signature': packet['signature']='00'*64
                        if fault=='replay': packet=saved
                        if fault=='dimension': packet['masked']=packet['masked'][:-1]
                        if fault=='residue': packet['masked'][0]=-1
                        if fault=='identity': packet['client']=names[1]
                    saved=packet; send({'kind':'upload','packet':packet})
                else:
                    body={'client':a.site,'round':sess(i),'values':v.tolist()}; send({'kind':'clear','packet':dict(body,signature=key.sign(DOMAIN+canonical(body)).hex())})
                result=np.asarray(peer.receive('aggregate','sum'),dtype=float)
                if result.shape!=(d,) or not np.isfinite(result).all(): raise ValueError('Bad aggregate')
                completed+=1
    except (SecureAggregationError,OSError,EOFError,ValueError) as e:
        if not p['fault']: raise
        error={'type':type(e).__name__,'message':str(e)}
    write_json(a.output,dict(completed=completed,error=error,namespace=ns(),resources=stats()))
if __name__=='__main__': main()
