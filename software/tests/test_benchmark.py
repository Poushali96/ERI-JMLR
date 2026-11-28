import unittest
import json
import numpy as np
from eri_bench.benchmark import benchmark_pairs
from eri_bench.reporting import to_csv,to_html

class Adapter:
    def __init__(self): self.seeds=[]
    def explain(self,x,*,target,seed):
        self.seeds.append(seed)
        return x.copy(),5

class BenchmarkTests(unittest.TestCase):
    def test_matched_cost_and_reports(self):
        x=np.array([[1.,2.],[3.,4.]])
        p=np.array([[.8,.2],[.1,.9]])
        a,b=Adapter(),Adapter()
        r=benchmark_pairs(a,b,x,x,p,p,[0,1],protocol="S <test>",replicates=4,seed=123)
        self.assertEqual(r.forward_rows,80)
        self.assertEqual(r.endpoint_costs,(40,40))
        self.assertEqual(len(set(a.seeds+b.seeds)),16)
        self.assertEqual(len(r.results),4)
        self.assertEqual(r.self_noise,(0.,0.))
        for v in r.results.values():
            self.assertAlmostEqual(v["eri"],1.,places=6)
            self.assertEqual(v["admissible"],2)
        self.assertEqual(json.loads(r.to_json())["forward_rows"],80)
        self.assertIn("all_replicates_0.5",to_csv(r))
        self.assertIn("S &lt;test&gt;",to_html(r))
    def test_ineligible_and_targets(self):
        x=np.array([[1.,2.]])
        p=np.array([[.8,.2]])
        q=p[:,::-1]
        r=benchmark_pairs(Adapter(),Adapter(),x,x,p,q,[0],protocol="D")
        self.assertEqual(r.self_noise,(None,None))
        self.assertIsNone(r.results["averaged"]["eri"])
        with self.assertRaises(ValueError):
            benchmark_pairs(Adapter(),Adapter(),x,x,p,q,[1],protocol="D")

if __name__=="__main__": unittest.main()
