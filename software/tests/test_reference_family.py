import unittest
import numpy as np
from eri_reliability.reference_family import reference_range,bounded_reference_certificate
class ReferenceFamilyTests(unittest.TestCase):
    def test_range(self): self.assertEqual(reference_range([-.2,.1,.4]),(-.2,.4))
    def test_convex_combinations(self):
        x=np.array([-.2,.1,.4]); w=np.random.default_rng(7).dirichlet(np.ones(3),100); lo,hi=reference_range(x); self.assertTrue(np.all((w@x>=lo)&(w@x<=hi)))
    def test_certificate(self):
        lo,hi=bounded_reference_certificate(np.full((10000,2),.4),1); self.assertGreater(lo,0); self.assertLessEqual(lo,.4);self.assertGreaterEqual(hi,.4)
    def test_small_sample(self): self.assertEqual(bounded_reference_certificate([[.2,.3]],1),(-1.,1.))
    def test_invalid(self):
        with self.assertRaises(ValueError): bounded_reference_certificate([[2]],1)
        with self.assertRaises(ValueError): reference_range([])
if __name__=="__main__":unittest.main()
