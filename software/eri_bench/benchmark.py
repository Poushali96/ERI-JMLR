"""Matched-call benchmarking for declared endpoint pairs.
No automatic perturbation, target selection, or scientific validity claim.
"""
from dataclasses import dataclass, asdict
import json
import numpy as np
from . import evaluate_pairs
from .explainers import collect_replicates
from eri_reliability.core import directional_distance, group_sum

@dataclass(frozen=True)
class BenchmarkReport:
    protocol: str
    replicates: int
    seed: int
    forward_rows: int
    endpoint_costs: tuple
    self_noise: tuple
    results: dict

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(),allow_nan=False,indent=2)

def benchmark_pairs(adapter_a,adapter_b,inputs_a,inputs_b,p,q,targets, *,
                    protocol,replicates=4,seed=0,shrinkages=(0.5,1.0),
                    groups=None,norm_bound=None,alpha=.05,max_width=.5):
    """Compare estimators on exactly the same collected calls.
    protocol is a caller-declared axis and transformation description.
    Inputs must already be paired, with the same explicit attribution target
    per pair. Caller establishes alignment and scientific validity.
    Forward rows count explanation calls only, not probability evaluation,
    and are not comparable FLOPs across explainer families.
    """
    if not isinstance(protocol,str) or not protocol.strip():
        raise ValueError("Declare protocol")
    if int(replicates)!=replicates or replicates<4 or replicates%2:
        raise ValueError("Require even replicate count >=4")
    a,b=np.asarray(inputs_a,float),np.asarray(inputs_b,float)
    p,q=np.asarray(p,float),np.asarray(q,float)
    targets=np.asarray(targets)
    if a.ndim!=2 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Require finite matched flat inputs")
    if p.ndim!=2 or p.shape!=q.shape or len(p)!=len(a) or p.shape[1]<2 or targets.shape!=(len(a),):
        raise ValueError("Invalid probabilities or targets")
    if not all(np.isfinite(z).all() and (z>=0).all() and np.allclose(z.sum(1),1) for z in (p,q)):
        raise ValueError("Invalid probabilities")
    if not np.array_equal(targets,np.argmax(p,axis=1)):
        raise ValueError("Targets must match original predicted classes")
    shrinkages=tuple(float(s) for s in shrinkages)
    if any(not 0<=s<=1 for s in shrinkages) or len(set(shrinkages))!=len(shrinkages):
        raise ValueError("Use distinct shrinkages in [0,1]")
    if groups is not None:
        groups=tuple(tuple(g) for g in groups)
    seeds=np.random.SeedSequence(seed).spawn(2)
    left,lc=collect_replicates(adapter_a,a,targets,replicates=replicates,seed=int(seeds[0].generate_state(1)[0]))
    right,rc=collect_replicates(adapter_b,b,targets,replicates=replicates,seed=int(seeds[1].generate_state(1)[0]))
    common=dict(groups=groups,norm_bound=norm_bound,alpha=alpha,max_width=max_width)
    results={}
    for name,opts in [("averaged",dict(estimator="averaged")),("paired",dict(estimator="paired"))]+[(f"all_replicates_{s:g}",dict(estimator="all_replicates",shrinkage=s)) for s in shrinkages]:
        results[name]=evaluate_pairs(left,right,p,q,**common,**opts).to_dict()
    l,r=left,right
    if groups is not None:
        l,r=group_sum(l,groups),group_sum(r,groups)
    ok=results["averaged"]["accepted"]
    sn=[]
    for z in (l,r):
        d=np.asarray(directional_distance(z[:,::2],z[:,1::2]))
        sn.append(float(d[np.asarray(ok)].mean()) if any(ok) else None)
    return BenchmarkReport(protocol,int(replicates),int(seed),int(lc.sum()+rc.sum()),(int(lc.sum()),int(rc.sum())),tuple(sn),results)
