import os, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from eb_math import plain,local,design,r1,decode1,R,ALPHA
from eb_lab import run_lab
from run_v15b import plan,compare
class Tests(unittest.TestCase):
    def data(self):
        rg=np.random.default_rng(3); rows={f's{i}':rg.normal(size=(150+i,8)) for i in range(4)}; return rows,rg.normal(size=(100,8)),rg.normal(size=(200,8))
    def test_ridge(self):
        rows,pre,test=self.data(); s=plain(rows,pre,test); a=np.vstack(list(rows.values())); z=design(a,np.array(s['mean']),np.array(s['sd'])); np.testing.assert_allclose(s['model'],np.linalg.solve(z.T@z/len(z)+ALPHA*R,z.T@a[:,7]/len(z)),atol=1e-12)
    def test_plan(self):
        self.assertEqual(len(plan(True)['fits']),45); self.assertEqual(len(plan(False)['fits']),2)
    def test_mtls(self):
        rows,pre,test=self.data(); p=dict(counts={k:len(v) for k,v in rows.items()},config={'rounds':5},dimension=7); x=plain(rows,pre,test); s=run_lab(p,rows,pre,{'all':test},30,isolated=os.getenv('SECFED_TEST_ISOLATED')=='1'); self.assertEqual(s['tls_versions'],['TLSv1.3']); self.assertEqual(len(s['rounds']),5); self.assertEqual(s['alpha'],x['alpha']); np.testing.assert_allclose(list(s['target_scores'].values()),list(x['target_scores'].values()),atol=1e-7); np.testing.assert_allclose(s['prior_diag'],x['prior_diag'],atol=1e-7)
if __name__=='__main__': unittest.main()
