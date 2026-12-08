import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from detectors import CAL,METHODS,innovation,scores,replay
from run_v15f import plan,summarize
import pandas as pd
class Tests(unittest.TestCase):
    def test_energy(self):
        rng=np.random.default_rng(7); Z=rng.normal(size=(20,8)); y=rng.normal(size=20); th=rng.normal(size=8); P=np.diag(np.linspace(.1,.9,8)); sk=.7
        z,e,*_=innovation(Z,y,th,P,sk); r=y-Z@th; C=sk*np.eye(len(y))+Z@P@Z.T
        self.assertAlmostEqual(e,r@np.linalg.solve(C,r)/len(y),places=11); self.assertAlmostEqual(z,r.mean()/np.sqrt(C.sum()/len(y)**2),places=11)
    def test_calibration_causal(self):
        z=np.array([9,2,2,2,2,2,8,8,8,8,8,8.]); en=np.ones(12); a,c=scores(z,en,20); zz=z.copy(); zz[8:]=100; b,d=scores(zz,en,20)
        self.assertEqual(c,d); self.assertEqual(a[:8],b[:8]); self.assertTrue(a[0]['Original full horizon'][1]); self.assertFalse(a[0]['Original matched'][2]); self.assertFalse(a[5]['Local robust'][1]); self.assertTrue(a[6]['Local robust'][1])
    def test_energy_detector(self):
        z=np.zeros(12); en=np.r_[np.ones(5),np.repeat(10.,7)]; a,c=scores(z,en,100); self.assertTrue(any(x['Energy EWMA'][1] for x in a[5:])); self.assertFalse(any(x['CUSUM'][1] for x in a))
    def test_replay(self):
        rng=np.random.default_rng(4); a={m:rng.normal(size=(120,8)) for m in range(12)}; hp=dict(mean=[0]*7,sd=[1]*7,model=[0]*8,prior_diag=[.2]*8,drift_diag=[.01]*8,noise=1.,nu0=10.)
        x,e=replay(a,list(range(12)),hp,1,20,0,'none'); y,f=replay(a,list(range(12)),hp,1,20,0,'abrupt_1'); np.testing.assert_array_equal(x[:CAL],y[:CAL]); np.testing.assert_array_equal(e[:CAL],f[:CAL]); self.assertGreater(y[CAL],x[CAL]); self.assertTrue(np.all(e>0))
    def test_summary(self):
        rows=[]
        for method in METHODS:
            for sc in ('none','abrupt_1'):
                for t in ('a','b'):
                    flag=sc!='none'; rows.append(dict(mode='full',fold='f',nlab=20,scenario=sc,detector=method,target=t,post_alarm=flag,active_alarm=flag,delay=0 if flag else -1,censored_delay=0 if flag else 7,any_alarm=flag))
        s,c=summarize(pd.DataFrame(rows)); self.assertTrue(c.all_pass.all()); self.assertTrue((s.loc[s.scenario=='none','post_alarm_rate']==0).all())
    def test_plan(self):
        p=plan(True); self.assertEqual(p['calibration_months'],5); self.assertEqual(len(p['detectors']),6); self.assertEqual(len(p['reference_sha256']),6); self.assertNotEqual(p,plan(False))
if __name__=='__main__': unittest.main()
