import sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import run_weight as w

class Test(unittest.TestCase):
    def test_plan(self):
        p=w.plan(); self.assertEqual(len(p['sites']),8); self.assertNotIn('selected',p['methods']); self.assertEqual(p['target'],'log1p(fish_weight_g)')
    def test_indivisible_blocks(self):
        d=pd.DataFrame({c:[1.,2.,3.,4.] for c in w.FE}); d[w.TARGET]=[100,100,100,200]; d['t']=pd.to_datetime(['2021-07-09 12:00','2021-07-10 12:00','2021-07-11 12:00','2021-07-12 12:00']); d['block']=[1,1,1,2]; d['interval']=[1,1,1,2]
        self.assertEqual(len(w.slice_blocks(d,None,'2021-07-10')),0)
        q=w.slice_blocks(d,'2021-07-10',None); self.assertEqual(list(q.block),[2]); rows,days=w.interval_rows(q); self.assertEqual(rows.shape,(1,7)); self.assertAlmostEqual(rows[0,-1],np.log1p(200))
        rows,_=w.interval_rows(d.iloc[:0]); self.assertEqual(rows.shape,(0,7))
    def test_synthetic_loso(self):
        st=w.v.Store(); names=['a','b','c','d']; gen=np.random.default_rng(21)
        for j,n in enumerate(names):
            x=gen.normal(size=(48,6)); y=4+.2*x[:,0]+.1*j; rows=np.c_[x,y]
            for cut,size in [('2021-07-10',10 if n=='a' else 17),('2021-07-20',22),('2021-08-10',32)]: st.add_train((cut,n),rows[:size])
            for i in (0,1):
                for label in ('val','test'):
                    start=22 if i==0 else 32; z=rows[start:start+10]; days=pd.date_range('2021-08-10',periods=len(z)).strftime('%Y-%m-%d').to_numpy(); st.add_eval((i,label,n),z,days)
        info=w.coverage(st,names)[0]; self.assertNotIn('a',info['donors']); self.assertEqual(info['caps'],[0,5,10,15]); self.assertEqual(len(info['unavailable_caps']),2)
        # Verify target values have no influence on any hyperparameter selection.
        core=w.v.original_core(); cache={}; tune=w.tune(st,info,core,cache)
        st.prefix[('2021-07-10','a')][:,-1]+=1000
        self.assertEqual(tune,w.tune(st,info,core,cache))
        r=w.evaluate_target(st,info,core,cache); self.assertEqual(len(r['records']),20); self.assertEqual(set(r['records'][0]['rmse']),{'donor_mean','fed_global'}); self.assertEqual(set(r['records'][1]['rmse']),set(w.METHODS)); self.assertTrue(all(np.isfinite(list(x['rmse'].values())).all() for x in r['records'])); self.assertTrue(w.summarize(r['records']))
        # Verify score keys can be consumed by the original V12D target evaluator.
        sys.path.insert(0,str(w.ROOT/'correction_v12d')); import target_eval
        g=w.v.fit_global(st,w.FOLDS[0][1],info['donors'],0,tune['config'],core)
        m={'all':np.sum(list(st.eval[(0,'test','a')].values()),axis=0)}
        p=dict(dataset='weight',seed=0,config=tune['config'],selections={str(x['cap']):x['selection'] for x in r['records'] if x['seed']==0})
        scored=target_eval.evaluate(st.prefix[(w.FOLDS[0][1],'a')],m,g,p)
        for a,b in zip(scored,[x for x in r['records'] if x['seed']==0]):
            for method in a['rmse']: self.assertAlmostEqual(a['rmse'][method],b['rmse'][method],places=8)
if __name__=='__main__': unittest.main()
