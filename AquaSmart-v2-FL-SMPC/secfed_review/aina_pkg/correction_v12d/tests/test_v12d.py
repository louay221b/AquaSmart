import sys, unittest, os
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_v12d as d
from secure_roles import local_round,scaler_from
class Test(unittest.TestCase):
    def test_constant(self):
        np.testing.assert_equal(scaler_from(np.zeros(2),np.array([0.,4.]))[1],[1.,2.])
    def test_rng(self):
        core=d.v.original_core(); g=np.random.default_rng(12); rows={n:g.normal(size=(k,3)) for n,k in [('a',31),('b',55),('c',82)]}; counts={n:len(x) for n,x in rows.items()}; c=dict(alpha=.01,epochs=2,lr=.03); w=np.zeros(3); rng=np.random.default_rng(3)
        expected=sum(core.local_train(a[:,:-1],a[:,-1],w,c['alpha'],rng,epochs=2,lr=.03)*len(a)/sum(counts.values()) for a in rows.values()); actual=sum(local_round(a[:,:-1],a[:,-1],w,c,np.random.default_rng(3),n,counts) for n,a in rows.items()); np.testing.assert_allclose(expected,actual,atol=1e-14)
    @unittest.skipUnless(sys.platform=='linux','Linux socket integration test')
    def test_mtls(self):
        g=np.random.default_rng(17); rows={n:g.normal(size=(k,3)) for n,k in [('a',31),('b',55),('c',82)]}; prefix=g.normal(size=(10,3)); test=g.normal(size=(50,3)); m={'all':np.c_[test[:,:-1],np.ones(len(test)),test[:,-1]].T@np.c_[test[:,:-1],np.ones(len(test)),test[:,-1]]}; c=dict(alpha=.01,epochs=1,lr=.03,rounds=3); p=dict(dataset='bdg2',fold=0,target='target',seed=3,config=c,counts={n:len(x) for n,x in rows.items()},dimension=2,selections={'0':{'fed_global':'fed_global'},'5':{'fed_sgd':'fed_sgd:0.01:1'}})
        isolated=os.environ.get("SECFED_TEST_ISOLATED")=="1"; s=d.run_lab(p,rows,prefix,m,30,isolated=isolated); core=d.v.original_core(); sc=d.v.scaler(np.vstack(list(rows.values()))[:,:-1]); sites={n:(d.v.xy(a,sc),d.v.xy(a,sc)) for n,a in rows.items()}; core.P=3; expected=core.fedavg(sites,list(rows),c['alpha'],3,T=3,lr=.03,epochs=1,mode='plain',track=True)['hist']; np.testing.assert_allclose(expected,s['history'],atol=1e-7); self.assertEqual(len(s['rounds']),6); self.assertEqual(s['isolated'],isolated); self.assertEqual(len(s['target_scores']),2)
if __name__=='__main__': unittest.main()
