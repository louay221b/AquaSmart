import os,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import run_v12e as e
from settings import SecureClient,SecureServer,SCALE
import numpy as np
class Test(unittest.TestCase):
    def test_plan(self):
        p=e.plan(); c=p['case_list']; self.assertEqual(len(c),146); self.assertEqual(len({(r['k'],r['dimension'],r['delay_ms'],r['seed'],r['mode'],r['fault']) for r in c}),len(c)); self.assertEqual(len(e.plan(True)['case_list']),10)
        for r in c:
            if not r['fault']: self.assertIn(dict(r,mode='plain' if r['mode']=='secure' else 'secure'),c)
    def test_maximum_dimension(self):
        clients={str(i):SecureClient(str(i)) for i in range(20)}; keys={n:c.identity_public_key for n,c in clients.items()}; session='test'; announcements=[c.start_round(session) for c in clients.values()]; rng=np.random.default_rng(0); vec={n:rng.uniform(-1,1,2048) for n in clients}; updates=[c.mask_update(vec[n],announcements,keys,tuple(keys),2048,SCALE) for n,c in clients.items()]; got,_=SecureServer(keys,2048).aggregate(announcements,updates,session); np.testing.assert_allclose(got,np.sum(list(vec.values()),axis=0),rtol=0,atol=20/(2*SCALE)+1e-12)
    def test_mtls_modes(self):
        for c in e.plan(True)['case_list'][:2]:
            with self.subTest(mode=c['mode']): self.assertTrue(e.run_case(c,isolated=os.environ.get('SECFED_TEST_ISOLATED')=='1')['passed'])
    def test_faults(self):
        for c in e.plan(True)['case_list'][-6:]:
            with self.subTest(fault=c['fault']): self.assertTrue(e.run_case(c,isolated=os.environ.get('SECFED_TEST_ISOLATED')=='1')['passed'])
if __name__=='__main__': unittest.main()
