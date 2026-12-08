import unittest, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_transfer_do as m

class TransferTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1)
        self.raw={}
        for i in range(3):
            x=rng.normal(size=(120,6)); y=x[:,0]+rng.normal(size=120)*.1
            self.raw[str(i)]=((x,y),(x[:20],y[:20]))
        self.run={'seed':0,'global_config':{'alpha':.001,'lr':.05,'epochs':1,'rounds':2},'sgd_config':{'alpha':.001,'lr':.01,'epochs':5}}
    def test_target_excluded(self):
        donors,scale,w,_=m.donor_fit(self.raw,'0',self.run)
        modified=dict(self.raw); modified['0']=((self.raw['0'][0][0]+1000,self.raw['0'][0][1]+1000),self.raw['0'][1])
        d2,s2,w2,_=m.donor_fit(modified,'0',self.run)
        self.assertNotIn('0',donors);np.testing.assert_array_equal(scale[0],s2[0]);np.testing.assert_array_equal(w,w2)
    def test_zero_shot_and_prefix_counts(self):
        rows=m.fit_target(self.raw,'0',self.run)
        self.assertEqual([v['target_train_windows'] for v in rows],list(m.CAPS))
        self.assertIsNone(rows[0]['rmse']['local_history']); self.assertIsNone(rows[0]['rmse']['fed_personalized'])
        self.assertIsNotNone(rows[0]['rmse']['persistence']);self.assertEqual(len({v['rmse']['fed_global'] for v in rows}),1)
    def test_future_target_labels_not_used(self):
        first=m.fit_target(self.raw,'0',self.run)
        modified=dict(self.raw);(x,y),test=modified['0']; yy=y.copy();yy[5:]+=1000; modified['0']=((x,yy),test)
        second=m.fit_target(modified,'0',self.run)
        self.assertEqual(first[1]['rmse'],second[1]['rmse'])
    def test_summary(self):
        rows=m.fit_target(self.raw,'0',self.run); summary=m.summarize(rows)
        self.assertEqual(len(summary),6);self.assertIsNone(summary[0]['fed_personalized_macro_rmse']); self.assertAlmostEqual(summary[1]['persistence_macro_rmse'],summary[1]['persistence_micro_rmse'])
    def test_constant_feature(self):
        x=np.ones((5,6)); scale=m.scaler([x]); self.assertTrue(np.isfinite(m.transform(x,scale)).all())
        self.assertTrue(np.isfinite(m.ridge(x,np.arange(5.),.001)).all())
    def test_original_plan(self):
        p=m.make_plan(m.SOURCE);self.assertEqual(len(p['sites']),8);self.assertEqual(p['seeds'],list(range(5)))

if __name__=='__main__': unittest.main()
