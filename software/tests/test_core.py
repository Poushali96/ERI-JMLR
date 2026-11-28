import math
import unittest
import numpy as np
from eri_reliability import *

class TestERI(unittest.TestCase):
    def test_direction_geometry(self):
        self.assertAlmostEqual(float(directional_distance([1,0],[0,3])),math.sqrt(2))
        self.assertEqual(float(directional_distance([1,0],[-1,0])),2)
        self.assertEqual(float(directional_distance([1,0],[5,0])),0)
    def test_zero_convention(self):
        self.assertEqual(float(directional_distance([0,0],[0,0])),0)
        self.assertEqual(float(directional_distance([0,0],[1,0])),1)
    def test_group_redistribution(self):
        g=group_sum([7,1,2],[[0,1],[2]])
        h=group_sum([1,7,2],[[0,1],[2]])
        self.assertEqual(float(directional_distance(g,h)),0)
    def test_invalid_group(self):
        with self.assertRaises(ValueError):group_sum([1,2],[[0,1],[1]])
    def test_admissibility(self):
        p=np.array([[1.,0.],[.9,.1],[.7,.3]])
        q=np.array([[1.,0.],[.5,.5],[.2,.8]])
        a=admissibility(p,q)
        np.testing.assert_array_equal(a.accepted,[True,False,False]);self.assertEqual(a.js_divergence[0],0)
    def test_js_known(self):
        self.assertAlmostEqual(float(admissibility([1,0],[0,1]).js_divergence),math.log(2))
    def test_empty_index(self):
        s=eri_index([.1,.2],[False,False]);self.assertTrue(math.isnan(s.eri));self.assertEqual(s.coverage,0)
    def test_no_imputation(self):
        with self.assertRaises(ValueError):eri_index([np.nan],[True])
    def test_eri(self):
        s=eri_index([0,1,2],[True,True,False]);self.assertAlmostEqual(s.eri,2/3);self.assertAlmostEqual(s.coverage,2/3)
    def test_deterministic_components(self):
        a=np.array([1.,2.]);b=np.array([2.,-1.]);r=quadratic_components(a,a,b,b)
        self.assertAlmostEqual(float(r.N),np.dot(a-b,a-b))
        self.assertAlmostEqual(float(corrected_distance(r).distance),float(directional_distance(a,b)))
        self.assertAlmostEqual(pooled_relative(r).value,math.sqrt(2))
    def test_undefined(self):
        r=quadratic_components([1,0],[-1,0],[1,0],[1,0]);c=corrected_distance(r)
        self.assertFalse(c.defined);self.assertTrue(np.isnan(c.distance))
    def test_cross_formula(self):
        a,b,c,d=[np.array(x) for x in [[1.,2],[2.,1],[1.,-1],[0.,1]]]
        e=sum(np.dot(x-y,x-y) for x in [a,b] for y in [c,d])/4-np.dot(a-b,a-b)/2-np.dot(c-d,c-d)/2
        self.assertAlmostEqual(float(quadratic_components(a,b,c,d).N),e)
    def test_clipping_flag(self):
        q=quadratic_components([1,0],[.1,0],[1,0],[1,0]);r=corrected_distance(q)
        self.assertTrue(r.clipped);self.assertGreater(r.cosine,1);self.assertEqual(r.distance,0)
    def test_interval(self):
        r=directional_interval(0,1,1,1000000,1)
        self.assertTrue(r.positive_norm_certified);self.assertLessEqual(r.lower,math.sqrt(2));self.assertGreaterEqual(r.upper,math.sqrt(2))
        r=directional_interval(0,.01,.01,1,1);self.assertEqual((r.lower,r.upper),(0,2))
    def test_gram_invariance(self):
        p=np.array([[1,1,0],[0,0,1]])
        self.assertEqual(gram_alignment_bound([1,2,3],[2,1,3],p,p[::-1]),0)
    def test_random_gram_bound(self):
        rng=np.random.default_rng(2027)
        for _ in range(500):
            g,h=rng.normal(size=(2,8));P=np.eye(8);Q=P+rng.normal(scale=.01,size=(8,8))
            b=gram_alignment_bound(g,h,P,Q)
            self.assertLessEqual(abs(float(directional_distance(P@g,P@h))-float(directional_distance(Q@g,Q@h))),b+1e-12)
    def test_stage_allocation(self):
        self.assertLess(sum(stage_alpha(.05,j) for j in range(1,10000)),.05)
    def test_bennett_factor(self):
        # bounded symmetric random variable, exact variance envelope
        a=.1;c=1.;v=1.;f=[math.exp(bennett_log_factor(q,0,v,c,a)) for q in [-1,1]]
        self.assertLessEqual(np.mean(f),1+1e-12)
    def test_sign_symmetry(self):
        vals=np.exp([sign_log_factor(q,.5) for q in [-2,0,2]])
        self.assertAlmostEqual(float(vals.mean()),1)
    def test_sign_not_mean_null(self):
        # Two independent mean-zero differences with asymmetric distributions.
        self.assertGreater(.82*math.exp(sign_log_factor(1,.5))+.18*math.exp(sign_log_factor(-1,.5)),1)

if __name__=="__main__":unittest.main()
