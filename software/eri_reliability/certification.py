"""Confidence-aware directional ERI reporting without changing frozen scores."""
from dataclasses import dataclass
import math
import numpy as np
from .core import quadratic_components, directional_interval, corrected_distance, Components

@dataclass(frozen=True)
class Certificate:
    estimate: float
    lower: float
    upper: float
    eri_lower: float
    eri_upper: float
    reportable: bool
    clipped: bool
    reason: str

def certify(a1,a2,b1,b2,*,norm_bound,alpha=.05,max_width=.5):
    """Fixed pair, independent quadruples, known deterministic call norm bound.

    The width threshold must be chosen before observing results. The ERI interval
    is for one pair, not an unconditional population average or selected subset.
    """
    arrays=[np.asarray(x,dtype=float) for x in (a1,a2,b1,b2)]
    if not math.isfinite(norm_bound) or norm_bound<=0 or not 0<alpha<1 or not 0<max_width<=2:
        raise ValueError("Invalid certificate configuration")
    if any(x.ndim!=2 or x.shape!=arrays[0].shape or min(x.shape)==0 or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Expected matched finite (quadruples,features) arrays")
    if any(np.any(np.linalg.norm(x,axis=1)>norm_bound) for x in arrays):
        raise ValueError("Observed call exceeds declared norm bound")
    c=quadratic_components(*arrays)
    p,m,mp=map(lambda z:float(np.mean(z)),(c.P,c.M,c.Mp))
    point=corrected_distance(Components(m+mp-2*p,p,m,mp))
    ci=directional_interval(p,m,mp,len(arrays[0]),norm_bound,alpha)
    reportable=ci.positive_norm_certified and ci.upper-ci.lower<=max_width
    reason=("informative_interval" if reportable else
            "uncertified_norm_or_infeasible_box" if not ci.positive_norm_certified else "interval_too_wide")
    return Certificate(float(point.distance),ci.lower,ci.upper,1/(1+ci.upper),1/(1+ci.lower),reportable,bool(point.clipped),reason)
