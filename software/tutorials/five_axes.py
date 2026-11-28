"""Runnable synthetic controls for the five ERI axes.

These are API tutorials, not new manuscript experiments or scientific validation.
Requires only NumPy and the installed package.
"""
import numpy as np
from eri_bench.axes import stability, redundancy, distribution, model_evolution, temporal

def run():
    rng=np.random.default_rng(42)
    p=np.array([[.8,.2],[.7,.3],[.9,.1]])
    x=np.array([[1.,2.,1.],[2.,1.,1.],[1.,1.,2.]])
    def draws(v):
        return v[:,None,:]+rng.normal(0,.03,(len(v),8,v.shape[1]))
    a=draws(x); b=draws(x+np.array([.01,0,0]))
    opts=dict(estimator="all_replicates",shrinkage=1.)
    results={}
    results["S"]=stability(a,b,p,p,epsilon=.02,input_distances=[.01]*3,**opts)
    # Exact signed-group invariance under a deterministic redistribution.
    exact=np.repeat(x[:,None,:],8,axis=1)
    mixed=exact.copy(); mixed[:,:,0]+=mixed[:,:,1]; mixed[:,:,1]=0
    results["R"]=redundancy(exact,mixed,p,p,groups=((0,1),(2,)),alpha_mix=1.,**opts)
    results["D"]=distribution(a,draws(x*np.array([1.,.5,1.])),p,p,shift="synthetic coordinate attenuation",**opts)
    results["M"]=model_evolution(a,draws(x[:,::-1]),p,p,input_ids_before=[0,1,2],input_ids_after=[0,1,2],**opts)
    results["T"]=temporal(a,p,subjects=["demo"]*3,times=[0,1,2],**opts)
    assert results["R"].result.eri is not None and abs(results["R"].result.eri-1)<1e-6
    assert results["T"].result.candidates==2
    for key,r in results.items():
        assert r.axis==key
        print(key,r.to_dict())
    return results

if __name__=="__main__":
    run()
