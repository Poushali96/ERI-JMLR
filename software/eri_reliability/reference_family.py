"""Finite reference-family validation certificates (v8 addendum)."""
import numpy as np

def reference_range(contrasts):
    """Sharp range over all convex combinations of finite reference contrasts."""
    a=np.asarray(contrasts,dtype=float)
    if a.ndim!=1 or len(a)==0 or not np.all(np.isfinite(a)):
        raise ValueError("Require a nonempty finite one-dimensional reference family")
    return float(a.min()),float(a.max())

def bounded_reference_certificate(improvements, bound, alpha=.05):
    """Simultaneous Hoeffding interval over all reference weights.

    Rows must be independent validation units, columns predeclared references.
    The caller must justify the known bound and common means.
    Not applicable to arbitrary correlations or dependent rows.
    """
    a=np.asarray(improvements,dtype=float)
    if a.ndim!=2 or min(a.shape)==0 or not np.isfinite(a).all() or not np.isfinite(bound) or bound<=0 or not 0<alpha<1 or np.any(np.abs(a)>bound):
        raise ValueError("Invalid bounded paired-loss inputs")
    n,k=a.shape; e=bound*np.sqrt(2*np.log(2*k/alpha)/n)
    lo,hi=reference_range(a.mean(axis=0))
    return max(-bound,lo-e),min(bound,hi+e)
