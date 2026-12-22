import unittest
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eri_bench.benchmark import benchmark_pairs
from eri_bench.visualization import plot_report

class Adapter:
    def explain(self,x,*,target,seed):
        return x.copy(),1

class VisualizationTests(unittest.TestCase):
    def test_render_and_missing(self):
        x=np.array([[1.,2.]])
        p=np.array([[.8,.2]])
        for q,expected in [(p,False),(p[:,::-1],True)]:
            with self.subTest(undefined=expected):
                r=benchmark_pairs(Adapter(),Adapter(),x,x,p,q,[0],protocol="S render")
                fig=plot_report(r)
                try:
                    self.assertEqual(len(fig.axes),2)
                    if expected:
                        self.assertTrue(any(t.get_text()=="undefined" for t in fig.axes[0].texts))
                    buf=io.BytesIO()
                    fig.savefig(buf,format="png")
                    self.assertTrue(buf.getvalue().startswith(b"\x89PNG"))
                finally:
                    plt.close(fig)

if __name__=="__main__": unittest.main()
