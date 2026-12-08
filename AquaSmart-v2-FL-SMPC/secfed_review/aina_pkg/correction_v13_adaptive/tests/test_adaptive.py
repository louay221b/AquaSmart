import ast, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import run_v13_adaptive as a
import numpy as np
import pandas as pd

class Test(unittest.TestCase):
    def test_original_rule(self):
        # Execute only the pure mathematical functions extracted from the archived original.
        src=a.HERE/'reference/twin_adaptive_original.py'; tree=ast.parse(src.read_text()); names={'prox','loo_mse','lam_rule','feats'}
        mod=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]); ns={'np':np,'EPS':a.EPS}; exec(compile(mod,str(src),'exec'),ns)
        rng=np.random.default_rng(42)
        for n in (5,10,15,20,100):
            Z=np.c_[rng.normal(size=(n,6)),np.ones(n)]; y=rng.normal(size=n); anchor=rng.normal(size=7); alpha=.001
            d,_,_=a.compatibility(Z,y,anchor,alpha); self.assertAlmostEqual(d,ns['feats'](Z,y,anchor,alpha),places=12)
            for lm,n0 in a.GRID:
                lam=a.lam_rule(n,d,lm,n0); self.assertAlmostEqual(lam,ns['lam_rule'](n,d,lm,n0),places=12)
                np.testing.assert_allclose(a.prox(Z,y,anchor,alpha,lam),ns['prox'](Z,y,anchor,alpha,lam),rtol=1e-10,atol=1e-10)
    def test_synthetic_weight(self):
        w=a.w; st=w.v.Store(); gen=np.random.default_rng(4); names=list('abcd')
        for j,n in enumerate(names):
            x=gen.normal(size=(64,6)); y=4+.2*x[:,0]+.1*j+gen.normal(size=64)*.03; rows=np.c_[x,y]
            for cut,size in [('2021-07-10',17),('2021-07-20',25),('2021-08-10',42)]: st.add_train((cut,n),rows[:size])
            for i in (0,1):
                for label,start in [('val',17 if i==0 else 25),('test',25 if i==0 else 42)]:
                    z=rows[start:start+8]; days=pd.date_range('2021-08-10',periods=len(z),freq='3D').strftime('%Y-%m-%d').to_numpy(); st.add_eval((i,label,n),z,days)
        info=w.coverage(st,names)[0]; core=w.v.original_core(); c=w.evaluate_target(st,info,core,{})
        t=a.tune(st,'weight',info,c['tuning']['config'],core,{})
        st.prefix[('2021-07-10','a')][:,-1]+=10000
        self.assertEqual(t,a.tune(st,'weight',info,c['tuning']['config'],core,{}))
        rr=a.evaluate(st,'weight',c,core,{})
        self.assertEqual(len(rr['records']),len(c['records'])); self.assertLess(rr['max_baseline_replay_delta'],1e-9)
        self.assertTrue(all(('adaptive_rule' in r['rmse'])==(r['cap']>0) for r in rr['records']))
        self.assertTrue(a.summarize(rr['records'])); self.assertTrue(a.bootstrap(rr['records'],draws=30))
        c['records'][0]['rmse']['fed_global']+=.5
        with self.assertRaisesRegex(ValueError,'Baseline replay mismatch'): a.evaluate(st,'weight',c,core,{})
    def test_synthetic_bdg2(self):
        v=a.v; st=v.Store(); gen=np.random.default_rng(5); names=list('abcd')
        for j,n in enumerate(names):
            x=gen.normal(size=(260,7)); rows=np.c_[x,3+.2*x[:,0]+j*.1+gen.normal(size=260)*.2]
            for cut,size in [('2016-07-01',110),('2017-01-01',150),('2017-07-01',190)]: st.add_train((cut,n),rows[:size])
            for i in (0,1):
                for label,start in [('val',110 if i==0 else 150),('test',150 if i==0 else 190)]:
                    z=rows[start:start+30]; days=pd.date_range('2017-01-01',periods=len(z)).strftime('%Y-%m-%d').to_numpy(); st.add_eval((i,label,n),z,days)
        info=v.coverage(st,'bdg2',names)[0]; core=v.original_core(); c=v.evaluate_target(st,'bdg2',info,core,{})
        r=a.evaluate(st,'bdg2',c,core,{})
        self.assertEqual(len(r['records']),30); self.assertLess(r['max_baseline_replay_delta'],1e-9); self.assertTrue(a.bootstrap(r['records'],draws=30))
if __name__=='__main__': unittest.main()
