import unittest
import numpy as np
import torch
from eri_bench.captum_adapter import CaptumAdapter
from eri_bench.benchmark import benchmark_pairs

class CaptumIntegration(unittest.TestCase):
    def setUp(self):
        self.model=torch.nn.Linear(3,2,bias=False).eval()
        with torch.no_grad():
            self.model.weight.copy_(torch.tensor([[1.,2.,3.],[-1.,.5,2.]]))
        self.x=np.array([.3,.7,1.2])
    def test_linear_exact(self):
        for method,expected in [('saliency',[-1,.5,2]),('input_x_gradient',self.x*np.array([-1,.5,2])),('integrated_gradients',self.x*np.array([-1,.5,2])),('smoothgrad',[-1,.5,2]),('gradient_shap',self.x*np.array([-1,.5,2]))]:
            with self.subTest(method=method):
                a=CaptumAdapter(self.model,method=method,n_steps=16,n_samples=8,stdev=0)
                g,n=a.explain(self.x,target=1,seed=7)
                np.testing.assert_allclose(g,expected,atol=1e-6)
                self.assertGreater(n,0)
    def test_seed_and_rng_restoration(self):
        model=torch.nn.Sequential(torch.nn.Linear(3,5),torch.nn.Tanh(),torch.nn.Linear(5,2)).eval()
        for method in ('smoothgrad','gradient_shap'):
            a=CaptumAdapter(model,method=method,n_samples=8)
            state=torch.random.get_rng_state().clone()
            npstate=np.random.get_state()
            g,n=a.explain(self.x,target=0,seed=42)
            h,k=a.explain(self.x,target=0,seed=42)
            np.testing.assert_array_equal(g,h)
            self.assertEqual(n,k)
            self.assertTrue(torch.equal(state,torch.random.get_rng_state()))
            np.testing.assert_array_equal(npstate[1],np.random.get_state()[1])
    def test_benchmark(self):
        a=CaptumAdapter(self.model,method='saliency')
        x=self.x[None,:]
        p=torch.softmax(self.model(torch.tensor(x,dtype=torch.float32)),dim=1).detach().numpy()
        r=benchmark_pairs(a,a,x,x,p,p,p.argmax(1),protocol='S identity',replicates=4)
        self.assertEqual(r.forward_rows,8)
        self.assertAlmostEqual(r.results['averaged']['eri'],1.)
    def test_training_rejected(self):
        self.model.train()
        with self.assertRaises(ValueError):
            CaptumAdapter(self.model).explain(self.x,target=0,seed=1)

if __name__=='__main__': unittest.main()
