import os,sys,tempfile,unittest,json,concurrent.futures
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from release_guard import initialize,reserve,policy_for,Denied
from ss_lab import run_lab
from ss_math import plain
from ss_eval import evaluate
from dp_regional import stat,sensitivity,noise_sd,study
from run_v15d import attacks,plan,write

class Tests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(13)
        def make(months,offset=0):
            return np.vstack([np.c_[x:=rng.normal(size=(125,7)),5+x@np.arange(7)/10+rng.normal(size=125)*(1+offset/5),np.full(125,m)] for m in months])
        rows={f's{i}':make(range(12),i) for i in range(4)}; test=make(range(12,24)); p=dict(target='target',target_index=0,seeds=[0],counts={k:len(v) for k,v in rows.items()},config={'rounds':5},dimension=7); return rows,test,p
    def test_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); pp=d/'plan.json'; write(pp,{'counts':{'a':3,'b':3}}); data=d/'data.npy'; np.save(data,np.ones((3,9))); pol=d/'policy.json'; write(pol,policy_for(pp,data,'a','r1')); ledger=d/'ledger'; initialize(ledger)
            with self.assertRaises(Denied): reserve(pol,ledger,pp,data,'a','alias')
            self.assertTrue(reserve(pol,ledger,pp,data,'a','r1')['reserved'])
            with self.assertRaises(Denied): reserve(pol,ledger,pp,data,'a','r1')
            write(pol,policy_for(pp,data,'a','r2'))
            with self.assertRaises(Denied): reserve(pol,ledger,pp,data,'a','r2')
            with self.assertRaises(Denied): reserve(pol,d/'missing',pp,data,'a','r2')
    def test_concurrent(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); pp=d/'plan.json'; write(pp,{'counts':{'a':3,'b':3}}); data=d/'data.npy'; np.save(data,np.ones((3,9))); pol=d/'policy.json'; write(pol,policy_for(pp,data,'a','r1')); ledger=d/'ledger'; initialize(ledger)
            def go(_):
                try: reserve(pol,ledger,pp,data,'a','r1'); return True
                except Denied: return False
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: self.assertEqual(sum(pool.map(go,range(8))),1)
    def test_mtls_guarded(self):
        rows,test,p=self.fixture(); q=plain(rows)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); s=run_lab(p,rows,np.empty((0,9)),{'all':test},30,os.getenv('SECFED_TEST_ISOLATED')=='1',d/'state','r1'); self.assertEqual(s['tls_versions'],['TLSv1.3']); self.assertEqual(len(s['rounds']),5)
            for k in ('mean','sd','model','noise','nu0','prior_diag','drift_diag'): np.testing.assert_allclose(q[k],s[k],atol=1e-7,rtol=0)
            ref=evaluate(test,q,p); np.testing.assert_allclose([r['rmse'] for r in ref['rmse']],[r['rmse'] for r in s['target_scores']['rmse']],atol=1e-7,rtol=0)
            a=attacks(d/'state',rows,p,'r1',d); self.assertEqual(len(a),4*7); self.assertTrue(all(x['denied'] for x in a))
    def test_dp_sensitivity(self):
        rows,test,p=self.fixture(); a=rows['s0']; b=a.copy(); b[0,:8]=1e5; self.assertLessEqual(np.linalg.norm(stat(a,len(a))-stat(b,len(a))),sensitivity(len(a)))
        self.assertGreater(noise_sd(100,.1),noise_sd(100,1)); self.assertEqual(len(study(rows,test,[0,1])),10)
    def test_plan(self): self.assertEqual(plan(True)['target'],'Bear'); self.assertEqual(len(plan(True)['seeds']),20)
if __name__=='__main__': unittest.main()
