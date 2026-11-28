"""All-replicate U-statistic components and fixed shrinkage alternatives."""
import numpy as np
from .core import Components, corrected_distance

def all_components(a,b,shrinkage=1.):
    """Independent iid calls at each endpoint; independent across endpoints.
    shrinkage=1 gives unbiased quadratic components, not an unbiased ratio.
    shrinkage=0 gives the plug-in quadratic components.
    """
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or min(len(a),len(b))<2 or not np.isfinite(a).all() or not np.isfinite(b).all() or not 0<=shrinkage<=1:
        raise ValueError("Invalid replicate arrays or shrinkage")
    ma,mb=a.mean(0),b.mean(0)
    p=float(ma@mb)
    m=float(ma@ma-shrinkage*np.sum(np.var(a,axis=0,ddof=1))/len(a))
    mp=float(mb@mb-shrinkage*np.sum(np.var(b,axis=0,ddof=1))/len(b))
    return Components(m+mp-2*p,p,m,mp)
