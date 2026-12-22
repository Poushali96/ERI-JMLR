"""Experimental ERI-Bench array API; not a deployment certificate."""
from dataclasses import dataclass, asdict
import json
import math
import numpy as np
from eri_reliability.core import admissibility, directional_distance, corrected_distance, quadratic_components, Components
from eri_reliability.all_replicates import all_components
from eri_reliability.adaptive_certificate import interval

@dataclass(frozen=True)
class Result:
    estimator: str
    eri: float | None
    mean_distance: float | None
    candidates: int
    admissible: int
    defined: int
    clipped: int
    admissibility_rate: float
    defined_rate: float | None
    distances: tuple
    accepted: tuple
    intervals: tuple | None
    certified_reportable: int | None
    def to_dict(self):
        return asdict(self)
    def to_json(self):
        return json.dumps(self.to_dict(), allow_nan=False)

def evaluate_pairs(a,b,p,q,*,estimator,shrinkage=None,groups=None,
                   norm_bound=None,alpha=.05,max_width=.5):
    """Matched arrays (pairs, independent replicates, features).
    p,q: probability vectors (pairs, classes); same class and fixed ERI tolerances.
    The caller establishes matching, independence, common target and alignment.
    If any admissible estimate is undefined, aggregate ERI is None.
    Certificates are marginal fixed-pair intervals for the population distance,
    not intervals on the aggregate ERI or simultaneous across pairs.
    norm_bound must be externally justified for the *aligned* calls.
    """
    a,b,p,q=map(lambda x:np.asarray(x,float),(a,b,p,q))
    if a.ndim!=3 or a.shape!=b.shape or min(a.shape)<1 or p.ndim!=2 or p.shape!=q.shape or len(p)!=len(a) or not all(np.isfinite(x).all() for x in (a,b,p,q)):
        raise ValueError("Expected finite matched arrays and probability vectors")
    if estimator not in ('averaged','paired','all_replicates'):
        raise ValueError("Choose an explicit estimator")
    if estimator!='all_replicates' and shrinkage is not None:
        raise ValueError("Shrinkage is only for all_replicates")
    if estimator=='all_replicates' and (shrinkage is None or not 0<=shrinkage<=1):
        raise ValueError("Specify shrinkage in [0,1]")
    if estimator=='all_replicates' and a.shape[1]<2:
        raise ValueError("At least two independent replicates per endpoint")
    if (estimator=='paired' or norm_bound is not None) and (a.shape[1]<4 or a.shape[1]%2):
        raise ValueError("Paired correction/certificates require an even replicate count >=4")
    if not 0<alpha<1 or not 0<max_width<=2:
        raise ValueError("Invalid confidence configuration")
    if norm_bound is not None and (not math.isfinite(norm_bound) or norm_bound<=0):
        raise ValueError("Invalid norm bound")
    if groups is not None:
        groups=tuple(tuple(g) for g in groups)
        from eri_reliability.core import group_sum
        a,b=group_sum(a,groups),group_sum(b,groups)
    ok=admissibility(p,q).accepted
    distances=[]; intervals=[]; clipped=defined=reported=0
    for i,(u,v) in enumerate(zip(a,b)):
        if not ok[i]:
            distances.append(None); intervals.append(None); continue
        if estimator=='averaged':
            d=float(directional_distance(u.mean(0),v.mean(0))); clip=False
        else:
            if estimator=='paired':
                c=quadratic_components(u[::2],u[1::2],v[::2],v[1::2])
                c=Components(*[float(np.mean(z)) for z in (c.N,c.P,c.M,c.Mp)])
            else: c=all_components(u,v,shrinkage)
            point=corrected_distance(c); d=float(point.distance); clip=bool(point.clipped)
        valid=bool(np.isfinite(d)); defined+=valid; clipped+=clip
        distances.append(d if valid else None)
        if norm_bound is not None:
            lo,hi,positive=interval(u[::2],u[1::2],v[::2],v[1::2],norm_bound=norm_bound,alpha=alpha,gram=True)
            report=bool(positive and hi-lo<=max_width)
            reported+=report
            intervals.append(dict(lower=float(lo),upper=float(hi),reportable=report))
        else: intervals.append(None)
    k=int(ok.sum())
    mean=float(np.mean([d for d in distances if d is not None])) if k and defined==k else None
    return Result(estimator,1/(1+mean) if mean is not None else None,mean,len(a),k,defined,clipped,k/len(a),defined/k if k else None,tuple(distances),tuple(map(bool,ok)),tuple(intervals) if norm_bound is not None else None,reported if norm_bound is not None else None)
