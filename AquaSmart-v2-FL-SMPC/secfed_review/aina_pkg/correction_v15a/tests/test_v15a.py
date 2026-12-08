import pathlib,sys,tempfile,unittest,pickle
import numpy as np
import pandas as pd
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import run_v15a as r
sys.path.insert(0,str(r.ORIG))
from secagg import secure_sum, Site
class Tests(unittest.TestCase):
    def test_reference_self(self):
        for _,_,names in r.TASKS:
            for n in names:
                with self.subTest(n=n): self.assertTrue(r.compare(n,r.ORIG/n,r.ORIG/n)['match'])
    def test_compare_changed(self):
        n='eb_pilot_results_ridgefix.csv'
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/n; a=pd.read_csv(r.ORIG/n); a.loc[0,'rmse']+=0.01; a.to_csv(p,index=False); self.assertFalse(r.compare(n,p,r.ORIG/n)['match'])
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/'cache.pkl'; p.write_bytes(pickle.dumps((['A'],{('A',m):np.ones((100,8)) for m in range(24)}))); self.assertEqual(len(r.cache_audit(p,['A'])),24)
    def test_secure_sum(self):
        v={i:[i+0.123456789,-i] for i in range(4)}
        np.testing.assert_allclose(secure_sum(v,S=10**9),np.sum(list(v.values()),axis=0),atol=2e-9,rtol=0)
        np.testing.assert_allclose(secure_sum(v,S=10**9,drop=(1,)),np.sum([v[i] for i in (0,2,3)],axis=0),atol=2e-9,rtol=0)
    def test_single_use(self):
        v={i:[float(i)] for i in range(4)}; sites={i:Site(i) for i in v}; secure_sum(v,sites=sites,stat_id='test');
        with self.assertRaises(PermissionError): secure_sum({i:v[i] for i in (0,1,2)},sites=sites,stat_id='test')
if __name__=='__main__': unittest.main()
