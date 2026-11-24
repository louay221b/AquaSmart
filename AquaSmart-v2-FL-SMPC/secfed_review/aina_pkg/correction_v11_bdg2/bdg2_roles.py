"""15 independent BDG2 clients + one coordinator, reusing V11 signed mTLS aggregation."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
from cryptography.hazmat.primitives import serialization

from bdg2_settings import (
    BASE, DIM, MODEL_DIM, STATS_DIM, METRICS_DIM, STATS_SCALE, VERSION,
    plan_for_seed, read_json, session_id,
)
sys.path.insert(0,str(BASE/'correction_v11'))
from roles import Peer, enroll_connections, sum_at_coordinator, sum_at_client
from settings import (
    SecureAggregationError, SecureClient, SecureServer, _client_tls_context,
    _server_tls_context, write_json,
)
from bdg2_learning import (
    load_bundle, feature_moments, normalizer, normalize_train,
    local_step, personalize, test_contribution, decode_metrics,
)


def isolation_probe():
    forbidden = ["/input/site.npz", "/proc/self/root/input/site.npz",
                 "/output/personalized.json", "/inbox", "/workspace"]
    blocked=[]
    for path in forbidden:
        try:
            fd=os.open(path,os.O_RDONLY|os.O_NONBLOCK)
        except (FileNotFoundError,PermissionError):
            blocked.append(path)
        else:
            os.close(fd)
            raise RuntimeError('Coordinator can read client-private path: '+path)
    return {'unreadable_paths':blocked,
            'mount_namespace':os.readlink('/proc/self/ns/mnt'),
            'pid_namespace':os.readlink('/proc/self/ns/pid')}


def coordinator(args, run, plan_hash, keys):
    probe=isolation_probe() if args.isolation_probe else None
    context=_server_tls_context(args.ca,args.cert,args.tls_key)
    session=lambda phase:session_id(args.run_id,plan_hash,run['seed'],phase)
    with ExitStack() as stack:
        listener=stack.enter_context(socket.create_server((args.host,args.port)))
        listener.settimeout(args.timeout)
        print(f'READY {listener.getsockname()[1]}',flush=True)
        started=time.perf_counter()
        peers=enroll_connections(listener,context,tuple(keys),stack,args.timeout)
        before=time.perf_counter()
        scaler,scaling=sum_at_coordinator(peers,SecureServer(keys,STATS_DIM,scale=STATS_SCALE),session('scaler'))
        history=[]
        model_server=SecureServer(keys,MODEL_DIM)
        for i in range(1,run['global_config']['rounds']+1):
            model,record=sum_at_coordinator(peers,model_server,session(f'train/{i}'))
            history.append({'round':i,'model':model.tolist(),**record})
        metrics,record=sum_at_coordinator(peers,SecureServer(keys,METRICS_DIM),session('test-metrics'))
        write_json(args.output,{
            'protocol':VERSION,'plan_sha256':plan_hash,'run_id':args.run_id,
            'seed':run['seed'],'sites':list(keys),'tls_versions':sorted({p.sock.version() for p in peers.values()}),
            'connection_wall_sec':before-started,'scaler':scaler.tolist(),'scaling':scaling,
            'rounds':history,'aggregate_test_moments':metrics.tolist(),
            'test_scores':decode_metrics(metrics),'evaluation':record,
            'coordinator_isolation':probe,
        })


def client(args,plan,run,plan_hash,keys):
    if args.site not in keys:
        raise ValueError('Unknown site identity')
    signing_key=serialization.load_pem_private_key(args.identity_key.read_bytes(),password=None)
    secure_client=SecureClient(args.site,signing_key=signing_key)
    if secure_client.identity_public_key!=keys[args.site]:
        raise ValueError('Local key differs from the pinned public key')
    training,moments=load_bundle(args.bundle,plan,run,args.site)
    sizes={name:info['train'] for name,info in plan['sites'].items()}
    test_total=sum(info['test'] for info in plan['sites'].values())
    context=_client_tls_context(args.ca,args.cert,args.tls_key)
    session=lambda phase:session_id(args.run_id,plan_hash,run['seed'],phase)
    with socket.create_connection((args.host,args.port),timeout=args.timeout) as raw:
        with context.wrap_socket(raw,server_hostname=args.server_dns) as sock:
            peer=Peer(sock)
            stats=feature_moments(training,sum(sizes.values()))
            aggregate=sum_at_client(peer,secure_client,keys,stats,session('scaler'),STATS_DIM,STATS_SCALE)
            scaler=normalizer(aggregate)
            train_xy=normalize_train(training,scaler)
            model=np.zeros(MODEL_DIM)
            rng=np.random.default_rng(run['seed'])
            conf=run['global_config']
            for i in range(1,conf['rounds']+1):
                part=local_step(train_xy,args.site,sizes,model,conf,rng)
                model=sum_at_client(peer,secure_client,keys,part,session(f'train/{i}'),MODEL_DIM)
            names=tuple(keys)
            personalized=personalize(train_xy,args.site,names,model,run)
            test=test_contribution(moments,model,personalized,scaler,len(names),test_total)
            sum_at_client(peer,secure_client,keys,test,session('test-metrics'),METRICS_DIM)
            if args.personal_output:
                write_json(args.personal_output,{'site':args.site,'parameters':personalized.tolist()})
            if args.isolation_probe:
                print(f'SITE_NS {os.readlink("/proc/self/ns/mnt")} {os.readlink("/proc/self/ns/pid")}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=('coordinator','site'))
    for name,kind in [('plan',Path),('seed',int),('run-id',str),('port',int),
                      ('ca',Path),('cert',Path),('tls-key',Path),('identities',Path)]:
        p.add_argument('--'+name,required=True,type=kind)
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--server-dns',default='localhost')
    p.add_argument('--timeout',type=float,default=180.)
    p.add_argument('--isolation-probe',action='store_true')
    for name in ('output','bundle','identity-key','personal-output'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--site')
    args=p.parse_args()
    if args.role=='coordinator' and not args.output: p.error('Coordinator requires --output')
    if args.role=='site' and not all((args.site,args.bundle,args.identity_key)):
        p.error('Site requires --site, --bundle and --identity-key')
    plan,run,plan_hash=plan_for_seed(args.plan,args.seed)
    pinned=read_json(args.identities)
    if set(pinned)!=set(plan['sites']):
        raise SecureAggregationError('Pinned signing-key registry does not match the public plan')
    keys={name:bytes.fromhex(pinned[name]) for name in plan['sites']}
    if args.role=='coordinator': coordinator(args,run,plan_hash,keys)
    else: client(args,plan,run,plan_hash,keys)

if __name__=='__main__':main()
