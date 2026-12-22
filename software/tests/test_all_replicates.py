import unittest
import numpy as np
from eri_reliability.all_replicates import all_components
from eri_reliability.core import corrected_distance,directional_distance

class AllReplicateTests(unittest.TestCase):
    def test_explicit_cross_products(self):
        rng=np.random.default_rng(72)
        a=rng.normal(size=(7,5)); b=rng.normal(size=(11,5))
        c=all_components(a,b)
        def u(x):
            g=x@x.T
            return (g.sum()-np.trace(g))/(len(x)*(len(x)-1))
        self.assertAlmostEqual(c.M,u(a))
        self.assertAlmostEqual(c.Mp,u(b))
        self.assertAlmostEqual(c.P,(a@b.T).mean())
        self.assertAlmostEqual(c.N,c.M+c.Mp-2*c.P)
    def test_plugin(self):
        a=np.array([[1.,2.],[2.,1.]])
        b=np.array([[1.,-1.],[2.,0.]])
        c=all_components(a,b,0)
        self.assertAlmostEqual(float(corrected_distance(c).distance),float(directional_distance(a.mean(0),b.mean(0))))
    def test_constant(self):
        a=np.tile([1.,0.],(5,1)); b=np.tile([0.,1.],(4,1))
        for s in (0,.25,.5,.75,1):
            self.assertAlmostEqual(float(corrected_distance(all_components(a,b,s)).distance),np.sqrt(2))
    def test_undefined(self):
        a=np.array([[1.,0.],[-1.,0.]])
        self.assertFalse(bool(corrected_distance(all_components(a,a)).defined))
    def test_bad_input(self):
        with self.assertRaises(ValueError): all_components([[1]],[[1]])
        with self.assertRaises(ValueError): all_components([[1],[2]],[[1],[2]],1.1)

if __name__=='__main__': unittest.main()
