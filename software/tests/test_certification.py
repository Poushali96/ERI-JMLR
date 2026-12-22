import unittest
import numpy as np
from eri_reliability.certification import certify

class TestCertificate(unittest.TestCase):
    def test_deterministic_orthogonal(self):
        a=np.tile([1.,0.],(20000,1))
        b=np.tile([0.,1.],(20000,1))
        c=certify(a,a,b,b,norm_bound=1.)
        self.assertTrue(c.reportable)
        self.assertAlmostEqual(c.estimate,np.sqrt(2))
        self.assertLessEqual(c.lower,np.sqrt(2))
        self.assertGreaterEqual(c.upper,np.sqrt(2))
        self.assertLessEqual(c.eri_lower,1/(1+np.sqrt(2)))
        self.assertGreaterEqual(c.eri_upper,1/(1+np.sqrt(2)))
    def test_zero_norm_abstention(self):
        a=np.zeros((10,2)); b=np.ones((10,2))
        c=certify(a,a,b,b,norm_bound=2.)
        self.assertFalse(c.reportable)
        self.assertEqual((c.lower,c.upper),(0.,2.))
        self.assertTrue(np.isnan(c.estimate))
    def test_small_budget_abstention(self):
        a=np.tile([1.,0.],(2,1))
        self.assertFalse(certify(a,a,a,a,norm_bound=1.).reportable)
    def test_bound_violation(self):
        a=np.ones((10,2))
        with self.assertRaises(ValueError):
            certify(a,a,a,a,norm_bound=1.)
    def test_shape_validation(self):
        a=np.ones((10,2)); b=np.ones((9,2))
        with self.assertRaises(ValueError):
            certify(a,a,b,b,norm_bound=2.)
if __name__=='__main__': unittest.main()
