import sys, os, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from run_v14d import v, statistics, solve_stats, run_lab
class Test(unittest.TestCase):
    def test_normal_equations(self):
        g=np.random.default_rng(9); a=g.normal(size=(70,7)); a[:,0]=3; sc=v.scaler(a[:,:-1]); x,y=v.xy(a,sc); N=len(y)
        z=sum(statistics(xx,yy,N) for xx,yy in [(x[:23],y[:23]),(x[23:],y[23:])]); r,c=solve_stats(z,7,.0001)
        np.testing.assert_allclose(r,v.ridge(x,y,.0001),atol=1e-12)
    def test_mtls(self):
        g=np.random.default_rng(42); rows={f's{i}':g.normal(size=(25+i,7)) for i in range(7)}; a=np.vstack(list(rows.values())); sc=v.scaler(a[:,:-1]); x,y=v.xy(a,sc); test=g.normal(size=(50,7)); z=np.c_[test[:,:-1],np.ones(len(test)),test[:,-1]]; m={'all':z.T@z}; p=dict(dataset='weight',fold=0,target='target',seed=0,config={'alpha':.0001,'rounds':1},counts={k:len(b) for k,b in rows.items()},dimension=6)
        s=run_lab(p,rows,test[:0],m,30,isolated=os.getenv('SECFED_TEST_ISOLATED')=='1'); r=v.ridge(x,y,.0001)
        np.testing.assert_allclose(r,s['model'],atol=1e-7); self.assertAlmostEqual(v.err(r,sc,m),s['target_scores']['rmse'],places=7); self.assertEqual(len(s['rounds']),4); self.assertEqual(s['tls_versions'],['TLSv1.3'])
if __name__=='__main__': unittest.main()
