"""Local fail-closed release authorization. Trusted site administrator provisions policy and ledger.
A reservation is consumed BEFORE network connection; no automatic retry, including after abort.
"""
import argparse, hashlib, json, sqlite3
from contextlib import closing
from pathlib import Path

class Denied(ValueError): pass

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def policy_for(plan_path, data_path, site, release_id):
    p=json.loads(Path(plan_path).read_text())
    return dict(workload='bdg2-state-space',release_id=release_id,site=site,cohort=sorted(p['counts']),plan_sha256=sha(plan_path),snapshot_sha256=sha(data_path))

def reserve(policy_path, ledger_path, plan_path, data_path, site, release_id):
    policy=json.loads(Path(policy_path).read_text())
    requested=policy_for(plan_path,data_path,site,release_id)
    if policy!=requested or site not in requested['cohort'] or len(requested['cohort'])<2:
        raise Denied('Local policy mismatch')
    # Unique per site/workload/snapshot, not caller-chosen release ID. The local snapshot is pinned.
    db=Path(ledger_path)
    if not db.is_file(): raise Denied('Ledger missing: fail closed')
    try:
        with closing(sqlite3.connect(db,timeout=30,isolation_level=None)) as c:
            c.execute('PRAGMA synchronous=FULL')
            c.execute('BEGIN IMMEDIATE')
            c.execute('INSERT INTO releases VALUES (?,?,?,?,?)',(site,policy['workload'],policy['snapshot_sha256'],release_id,policy['plan_sha256']))
            c.execute('COMMIT')
    except sqlite3.IntegrityError as e: raise Denied('Snapshot already reserved') from e
    except sqlite3.Error as e: raise Denied('Ledger unavailable or invalid') from e
    return {'site':site,'release_id':release_id,'reserved':True}

def initialize(path):
    p=Path(path)
    # Explicit offline provisioning only. Never invoked by a donor.
    with p.open('xb'): pass
    with closing(sqlite3.connect(p)) as c:
        c.execute('CREATE TABLE releases(site TEXT NOT NULL, workload TEXT NOT NULL, snapshot TEXT NOT NULL, release_id TEXT NOT NULL, plan TEXT NOT NULL, PRIMARY KEY(site,workload,snapshot))')
        c.commit()
    p.chmod(0o600)

def main():
    a=argparse.ArgumentParser(); a.add_argument('--policy',required=True); a.add_argument('--ledger',required=True); a.add_argument('--plan',required=True); a.add_argument('--input',required=True); a.add_argument('--site',required=True); a.add_argument('--release-id',required=True); p=a.parse_args()
    try: print(json.dumps(reserve(p.policy,p.ledger,p.plan,p.input,p.site,p.release_id)))
    except Denied as e: print('DENIED:',e); raise SystemExit(23)
if __name__=='__main__': main()
