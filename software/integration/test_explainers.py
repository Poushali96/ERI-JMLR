"""Integration tests; optional explainer dependencies installed by dedicated CI."""
import unittest
import numpy as np
from scipy.special import expit
from eri_bench.explainers import LimeAdapter,KernelShapAdapter,collect_replicates
from eri_bench.axes import stability

class AdapterIntegration(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(123).normal(size=(40,8))
        self.w=np.arange(1,9)/10
        self.calls=0
    def predict(self,z):
        self.calls+=len(z)
        p=expit(z@self.w)
        return np.column_stack([1-p,p])
    def check_adapter(self,adapter):
        self.calls=0
        a,n=adapter.explain(self.x[0],target=1,seed=123)
        self.assertEqual(n,self.calls)
        self.assertEqual(a.shape,(8,))
        self.assertTrue(np.isfinite(a).all())
        b,k=adapter.explain(self.x[0],target=1,seed=123)
        np.testing.assert_allclose(a,b,atol=1e-10)
        self.assertEqual(n,k)
        c,cost=collect_replicates(adapter,self.x[:2],[1,1],replicates=4,seed=19)
        self.assertEqual(c.shape,(2,4,8))
        self.assertEqual(cost.shape,(2,4))
        self.assertTrue((cost>0).all())
        d,_=collect_replicates(adapter,self.x[:2],[1,1],replicates=4,seed=20)
        p=self.predict(self.x[:2])
        r=stability(c,d,p,p,epsilon=0,input_distances=[0,0],estimator="averaged")
        self.assertEqual(r.result.admissible,2)
        self.assertTrue(np.isfinite(r.result.eri))
    def test_lime(self):
        self.check_adapter(LimeAdapter(self.x,self.predict,num_samples=100))
    def test_shap(self):
        adapter=KernelShapAdapter(self.x[:4],self.predict,nsamples=40)
        state=np.random.get_state()
        self.check_adapter(adapter)
        after=np.random.get_state()
        self.assertEqual(state[0],after[0])
        np.testing.assert_array_equal(state[1],after[1])
        self.assertEqual(state[2:],after[2:])
    def test_shap_efficiency(self):
        adapter=KernelShapAdapter(self.x[:4],self.predict,nsamples=256)
        g,_=adapter.explain(self.x[0],target=1,seed=123)
        expected=self.predict(self.x[:1])[0,1]-self.predict(self.x[:4])[:,1].mean()
        self.assertAlmostEqual(g.sum(),expected,places=7)
    def test_custom(self):
        class Adapter:
            def explain(self,x,*,target,seed):
                return x*np.random.default_rng(seed).normal(size=x.shape),0
        a,c=collect_replicates(Adapter(),self.x[:2],[1,0],replicates=4,seed=2)
        b,_=collect_replicates(Adapter(),self.x[:2],[1,0],replicates=4,seed=2)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a[:,0],a[:,1]))
        self.assertEqual(c.sum(),0)

if __name__=='__main__':unittest.main()
