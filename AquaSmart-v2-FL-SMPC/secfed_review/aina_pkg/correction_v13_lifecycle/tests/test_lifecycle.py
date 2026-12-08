import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_lifecycle as l
class Test(unittest.TestCase):
    def test_plan(self):
        p=l.plan(); self.assertEqual(len(p['sites']),15); self.assertEqual(len(p['configs']),5); self.assertEqual(len(p['hashes']),5)
        self.assertEqual(str(l.cutoff(12)), '2016-12-30 00:00:00')
        self.assertEqual(str(l.cutoff(14)), '2017-02-27 00:00:00')
    def test_windows(self):
        b={(0,'a',m,k):np.full((1,8),m+(.5 if k=='embargo' else 0)) for m in range(14) for k in ('full','embargo')}
        np.testing.assert_array_equal(l.window(b,['a'],0,12,'rolling3')['a'][:,0],[9,10,11.5])
        np.testing.assert_array_equal(l.window(b,['a'],0,14,'expanding')['a'][:,0],list(range(13))+[13.5])
    def test_policies(self):
        core=l.v.original_core(); names=['a','b','c']; rng=np.random.default_rng(4); b={}; mom={}
        for n in names:
            for m in range(24):
                x=rng.normal(size=(24,7)); y=x[:,0]+m*.03; a=np.c_[x,y]
                b[(0,n,m,'full')]=a; b[(0,n,m,'embargo')]=a[:-3]
                if m>=12:
                    z=np.c_[x,np.ones(len(y)),y]; mom[(n,m)]=z.T@z
        rec=dict(seed=0,global_config=dict(alpha=.001,lr=.05,epochs=1,rounds=2),sgd_config=dict(alpha=.001,lr=.05,epochs=2)); rec['sgd_config']['lr']=.05
        outputs=[l.run_seed(b,mom,names,rec,k,core) for k in l.WINDOWS]
        for o in outputs:
            rows=o['rows']; self.assertEqual(len(rows),180); last={r['policy']:r for r in rows if r['month']==12 and r['site']=='a'}
            self.assertEqual([last[p]['cum_rounds'] for p in l.POLICIES],[0,0,8,24,8]); self.assertEqual([last[p]['local_updates'] for p in l.POLICIES],[0,12,4,12,12]); self.assertTrue(all(np.isfinite(r['site_twin']) for r in rows))
            for r in rows:
                if r['month'] in (1,4,7,10) and r['policy']=='fed_m':
                    for p in ('fed_q','fed_q+local_m'):
                        q=next(x for x in rows if x['month']==r['month'] and x['site']==r['site'] and x['policy']==p); self.assertEqual(r['site_twin'],q['site_twin'])
        self.assertEqual([r['site_twin'] for r in outputs[0]['rows'] if r['policy']=='stale'],[r['site_twin'] for r in outputs[1]['rows'] if r['policy']=='stale'])
        self.assertEqual(len(l.summarize(outputs[0]['rows']+outputs[1]['rows'])),130)
if __name__=='__main__': unittest.main()
