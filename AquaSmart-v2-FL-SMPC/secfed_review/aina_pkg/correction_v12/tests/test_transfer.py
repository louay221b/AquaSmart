import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_transfer as v

class Tests(unittest.TestCase):
    def test_nested(self):
        small = v.indices(200, 5, 0, 'A')
        large = v.indices(200, 100, 0, 'A')
        self.assertTrue(set(small).issubset(large))
        np.testing.assert_array_equal(small, v.indices(200, 5, 0, 'A'))
        self.assertEqual(len(v.indices(200,0,0,'A')),0)
    def test_no_target_in_scaler(self):
        raw = {'A':np.array([[1.,2.],[3.,4.]]), 'B':np.array([[5.,6.],[7.,8.]]), 'T':np.array([[100.,200.]])}
        d,S,mu,sd = v.donor_data(raw,'T')
        self.assertNotIn('T',d); self.assertNotIn('T',S)
        np.testing.assert_allclose(mu,[4.])
        raw['T'] *= 100
        np.testing.assert_allclose(v.donor_data(raw,'T')[2], mu)
    def test_constant_scaler(self):
        m,s=v.scaler([np.array([[2.,3.]])]); np.testing.assert_allclose(s,[1.])
    def test_summary(self):
        scores=dict.fromkeys(v.METHODS); scores.update(local_ridge=2.,fed_personalized=1.)
        row=v.summarize([{'cap':5,'rmse':scores}])[0]
        self.assertEqual(row['wins'],1); self.assertEqual(row['mean_paired_gain'],1.)

if __name__=='__main__': unittest.main()
