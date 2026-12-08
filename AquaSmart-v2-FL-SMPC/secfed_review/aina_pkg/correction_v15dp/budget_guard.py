"""Trusted local administrator pins policy; accountant charges before any network operation.
Basic sequential composition per public calendar month. No reset or rollback protection.
"""
import sqlite3,json,hashlib
from pathlib import Path
from contextlib import closing
class Denied(ValueError): pass
# integer epsilon thousandths, delta billionths
CAP_E=1500; CAP_D=20000

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def initialize(p):
    p=Path(p)
    with p.open('xb'): pass
    with closing(sqlite3.connect(p)) as c:
        c.execute('CREATE TABLE charges (release TEXT NOT NULL, month TEXT NOT NULL, eps INTEGER NOT NULL, delta INTEGER NOT NULL, PRIMARY KEY(release,month))'); c.commit()
    p.chmod(0o600)
def policy_for(pp,data,site,rid):
    p=json.loads(Path(pp).read_text()); return dict(site=site,release=rid,plan_sha256=sha(pp),snapshot_sha256=sha(data),cohort=sorted(p['counts']),months=p['months'],eps=p['eps_units'],delta=p['delta_units'])
def reserve(policy,ledger,pp,data,site,rid):
    try:
        q=policy_for(pp,data,site,rid); p=json.loads(Path(pp).read_text())
        if json.loads(Path(policy).read_text())!=q or site not in q['cohort'] or len(q['cohort'])<2 or rid!=p['release_id']: raise Denied('Policy mismatch')
        e,d=q['eps'],q['delta']; months=q['months'];
        if type(e)!=int or type(d)!=int or not (0<e<=CAP_E and 0<d<=CAP_D) or d!=10000 or len(months)!=12 or len(set(months))!=12 or any(m not in [f'2016-{i:02}' for i in range(1,13)] for m in months): raise Denied('Invalid budget or calendar')
        if not Path(ledger).is_file(): raise Denied('Ledger missing')
        with closing(sqlite3.connect(ledger,timeout=30,isolation_level=None)) as c:
            c.execute('PRAGMA synchronous=FULL'); c.execute('BEGIN IMMEDIATE')
            if c.execute('SELECT 1 FROM charges WHERE release=?',(rid,)).fetchone(): raise Denied('Replay')
            for m in months:
                ee,dd=c.execute('SELECT COALESCE(SUM(eps),0),COALESCE(SUM(delta),0) FROM charges WHERE month=?',(m,)).fetchone()
                if ee+e>CAP_E or dd+d>CAP_D: raise Denied('Budget exceeded')
            c.executemany('INSERT INTO charges VALUES(?,?,?,?)',[(rid,m,e,d) for m in months]); c.execute('COMMIT')
        return True
    except (sqlite3.Error,OSError,KeyError,TypeError,json.JSONDecodeError) as e: raise Denied('Invalid local state') from e
