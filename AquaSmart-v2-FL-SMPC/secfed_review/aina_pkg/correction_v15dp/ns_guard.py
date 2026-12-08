"""Keep sandboxes live until their distinct namespace IDs have been checked."""
import re, time
from pathlib import Path

def wait_release(timeout, gate=Path('/public/namespace_verified')):
    deadline=time.monotonic()+timeout
    while not gate.is_file():
        if time.monotonic()>=deadline:
            raise TimeoutError('Namespace verification gate not released')
        time.sleep(.02)

def verify_namespaces(ns, names, host):
    expected={'coordinator',*names,'target'}
    if set(ns)!=expected: raise ValueError('Missing namespace evidence')
    for role, pair in ns.items():
        if len(pair)!=2 or any(not re.fullmatch(kind+r':\[\d+\]',value) for kind,value in zip(('mnt','pid'),pair)):
            raise ValueError(f'Malformed namespace evidence for {role}: {pair}')
    for i,kind in enumerate(('mount','pid')):
        ids=[v[i] for v in ns.values()]
        if len(set(ids))!=len(expected) or host[i] in ids:
            raise ValueError(f'{kind} namespace separation failed while actors are live: {ns}; host={host}')
