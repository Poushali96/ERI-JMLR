import json
import unittest
import numpy as np
from eri_bench import evaluate_pairs
from eri_bench.axes import stability,redundancy,distribution,model_evolution,temporal

class BenchTests(unittest.TestCase):
    def setUp(self):
        self.a=np.tile([1.,0.],(3,4,1))
        self.b=np.tile([0.,1.],(3,4,1))
        self.p=np.tile([.8,.2],(3,1))
        self.kw=dict(estimator='all_replicates',shrinkage=1.)
    def test_estimators(self):
        for kw in (dict(estimator='averaged'),dict(estimator='paired'),self.kw):
            r=evaluate_pairs(self.a,self.b,self.p,self.p,**kw)
            self.assertAlmostEqual(r.eri,1/(1+np.sqrt(2)))
            self.assertEqual(r.defined,3)
    def test_admissibility(self):
        q=self.p.copy();q[0]=[.2,.8]
        r=evaluate_pairs(self.a,self.b,self.p,q,**self.kw)
        self.assertEqual(r.accepted,(False,True,True))
        self.assertEqual(r.admissible,2)
        self.assertIsNone(r.distances[0])
        self.assertEqual(json.loads(r.to_json())['admissible'],2)
    def test_no_admissible(self):
        r=evaluate_pairs(self.a,self.b,self.p,self.p[:,::-1],**self.kw)
        self.assertIsNone(r.eri)
        self.assertIsNone(r.defined_rate)
    def test_undefined(self):
        a=self.a.copy();a[0]=[[1,0],[-1,0],[1,0],[-1,0]]
        r=evaluate_pairs(a,self.b,self.p,self.p,**self.kw)
        self.assertIsNone(r.eri);self.assertEqual(r.defined,2)
        self.assertIsNone(json.loads(r.to_json())['distances'][0])
    def test_group_alignment(self):
        r=redundancy(self.a,self.b,self.p,self.p,groups=[[0,1]],alpha_mix=.5,**self.kw)
        self.assertEqual(r.axis,'R');self.assertAlmostEqual(r.result.eri,1.)
    def test_stability(self):
        r=stability(self.a,self.a,self.p,self.p,epsilon=.2,input_distances=[.1,.2,0],**self.kw)
        self.assertEqual(r.axis,'S')
        with self.assertRaises(ValueError):
            stability(self.a,self.b,self.p,self.p,epsilon=.1,input_distances=[.2,0,0],**self.kw)
    def test_distribution(self):
        self.assertEqual(distribution(self.a,self.b,self.p,self.p,shift='noise',**self.kw).axis,'D')
    def test_model(self):
        r=model_evolution(self.a,self.b,self.p,self.p,input_ids_before=[1,2,3],input_ids_after=[1,2,3],**self.kw)
        self.assertEqual(r.axis,'M')
        with self.assertRaises(ValueError):
            model_evolution(self.a,self.b,self.p,self.p,input_ids_before=[1,2,3],input_ids_after=[2,1,3],**self.kw)
    def test_temporal(self):
        r=temporal(self.a,self.p,subjects=['a','b','a'],times=[1,1,2],**self.kw)
        self.assertEqual(r.axis,'T');self.assertEqual(r.result.candidates,1)
        with self.assertRaises(ValueError):
            temporal(self.a,self.p,subjects=['a','b','a'],times=[2,1,1],**self.kw)
    def test_certificate(self):
        r=evaluate_pairs(self.a,self.b,self.p,self.p,norm_bound=1.,**self.kw)
        self.assertEqual(len(r.intervals),3)
        self.assertEqual(r.certified_reportable,0)
        with self.assertRaises(ValueError):
            evaluate_pairs(self.a,self.b,self.p,self.p,norm_bound=.5,**self.kw)
    def test_explicit_shrinkage(self):
        with self.assertRaises(ValueError):
            evaluate_pairs(self.a,self.b,self.p,self.p,estimator='all_replicates')

if __name__=='__main__':unittest.main()
