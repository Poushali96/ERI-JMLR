"""Fixed-sample variance-adaptive and Gram-constrained distance intervals.

Independent iid quadruples, deterministic known call norm bound B.
Empirical Bernstein: Maurer and Pontil (2009), Theorem 4, applied to both
tails of each bounded scalar. Bonferroni across all scalar coordinates.
The Gram constraint additionally uses N=M+Mp-2P, a bounded unbiased
contrast. No Gaussian approximation or post-selection coverage claim.
"""
import math
import numpy as np
from .core import quadratic_components

def _radius(x,lo,hi,delta,method):
    n=len(x); R=hi-lo
    if method=='hoeffding':
        return R*math.sqrt(math.log(2/delta)/(2*n))
    if method=='bernstein':
        return math.sqrt(2*np.var(x,ddof=1)*math.log(4/delta)/n)+7*R*math.log(4/delta)/(3*(n-1))
    raise ValueError("Unknown method")

def interval(a1,a2,b1,b2,*,norm_bound,alpha=.05,method='bernstein',gram=False):
    xs=[np.asarray(x,float) for x in (a1,a2,b1,b2)]
    B=float(norm_bound)
    if not math.isfinite(B) or B<=0 or not 0<alpha<1:
        raise ValueError("Invalid bound or alpha")
    if any(x.ndim!=2 or x.shape!=xs[0].shape or x.shape[0]<2 or x.shape[1]<1 or not np.isfinite(x).all() for x in xs):
        raise ValueError("Need matched finite arrays with at least two quadruples")
    if any(np.any(np.linalg.norm(x,axis=1)>B*(1+1e-12)) for x in xs):
        raise ValueError("Norm bound exceeded")
    c=quadratic_components(*xs); k=4 if gram else 3
    def box(x,lo,hi,physical_lo,physical_hi):
        e=_radius(x,lo,hi,alpha/k,method)
        return max(physical_lo,float(np.mean(x))-e),min(physical_hi,float(np.mean(x))+e)
    ml,mh=box(c.M,-B*B,B*B,0,B*B)
    ql,qh=box(c.Mp,-B*B,B*B,0,B*B)
    pl,ph=box(c.P,-B*B,B*B,-B*B,B*B)
    if ml<=0 or ql<=0 or ml>mh or ql>qh or pl>ph:
        return 0.,2.,False
    denlo,denhi=math.sqrt(ml*ql),math.sqrt(mh*qh)
    corners=[p/d for p in (pl,ph) for d in (denlo,denhi)]
    cl,ch=max(-1.,min(corners)),min(1.,max(corners))
    if cl>ch: return 0.,2.,False
    lo,hi=math.sqrt(2-2*ch),math.sqrt(2-2*cl)
    if gram:
        # N=(a1-b1) dot (a2-b2), each difference norm <=2B.
        nl,nh=box(c.N,-4*B*B,4*B*B,0,4*B*B)
        if nl>nh: return 0.,2.,False
        # Identity N=(sqrt(M)-sqrt(Mp))^2 + sqrt(M Mp)*d^2.
        x0,x1,y0,y1=math.sqrt(ml),math.sqrt(mh),math.sqrt(ql),math.sqrt(qh)
        gaplo=max(0.,x0-y1,y0-x1)**2
        gaphi=max(abs(x0-y1),abs(x1-y0))**2
        dlo=math.sqrt(max(0.,nl-gaphi)/denhi)
        dhi=math.sqrt(max(0.,nh-gaplo)/denlo)
        lo,hi=max(lo,dlo),min(hi,dhi)
        if lo>hi: return 0.,2.,False
    return lo,hi,True
