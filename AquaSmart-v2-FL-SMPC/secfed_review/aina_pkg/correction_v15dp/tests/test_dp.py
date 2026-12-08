import os,sys,tempfile,unittest,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from dp_math import stat,sensitivity,sigma,simulate,EPS
from budget_guard import initialize,reserve,policy_for,Denied
from run_v15dp import config,write,plan,scores
from ss_lab import run_lab
class Tests(unittest.TestCase):
    def fixture(self):
        rg=np.random.default_rng(13)
        def make(months):
            return np.vstack([np.c_[x:=rg.normal(size=(125,7)),5+x@np.arange(7)/10+rg.normal(size=125),np.full(125,m)] for m in months])
        rows={f's{i}':make(range(12)) for i in range(4)}; return rows,make(range(12,24)),['s0','s1','s2','s3','target']
    def test_sensitivity(self):
        rg=np.random.default_rng(2); a=rg.normal(size=(100,8)); b=a.copy(); b[0]=1e8; self.assertLessEqual(np.linalg.norm(stat(a)-stat(b)),sensitivity(len(a))+1e-12); self.assertGreater(sigma(100,.1),sigma(100,1))
    def test_math(self):
        r,t,g=self.fixture(); p=config(g,'target',r,[0],'r1',1000); a=simulate(r,1,np.random.default_rng(1)); b=simulate(r,1,np.random.default_rng(1)); self.assertEqual(a,b); self.assertTrue(all(np.isfinite(x['rmse']) for x in scores(t,a,p).values()))
    def test_budget(self):
        r,t,g=self.fixture();
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); db=d/'db'; initialize(db); a=d/'a.npy'; np.save(a,r['s0']); pp=d/'p'; pol=d/'pol'
            def go(rid,e):
                write(pp,config(g,'target',r,[0],rid,e)); write(pol,policy_for(pp,a,'s0',rid)); return reserve(pol,db,pp,a,'s0',rid)
            self.assertTrue(go('one',1000));
            with self.assertRaisesRegex(Denied,'Replay'): go('one',1000)
            self.assertTrue(go('two',500));
            with self.assertRaisesRegex(Denied,'Budget exceeded'): go('three',500)
    def test_concurrent(self):
        r,t,g=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); db=d/'db'; initialize(db); a=d/'a.npy'; np.save(a,r['s0']); pp=d/'p'; pol=d/'pol'; write(pp,config(g,'target',r,[0],'one',1000)); write(pol,policy_for(pp,a,'s0','one'))
            def go(_):
                try: return reserve(pol,db,pp,a,'s0','one')
                except Denied: return False
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool: self.assertEqual(sum(pool.map(go,range(6))),1)
    def test_mtls(self):
        r,t,g=self.fixture(); p=config(g,'target',r,[0],'one',1000)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); ledger=d/'ledger'; ledger.mkdir()
            for site in r: (ledger/site).mkdir(); initialize(ledger/site/'ledger.sqlite')
            a=run_lab(p,r,np.empty((0,9)),{'all':t},30,os.getenv('SECFED_TEST_ISOLATED')=='1',d/'state','one',ledger); self.assertEqual(a['tls_versions'],['TLSv1.3']); self.assertEqual(len(a['rounds']),3); self.assertTrue(all(np.isfinite(a['model'])))
    def test_plan(self): self.assertEqual(plan(True)['actual_releases'],[1000,500]); self.assertEqual(len(plan(True)['seeds']),5)
if __name__=='__main__': unittest.main()
