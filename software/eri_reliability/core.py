"""Explicit target definitions and failure diagnostics from the frozen ERI framework.

The caller supplies matched inputs, prediction vectors, aligned maps and independent
replicate draws. The functions do not establish faithfulness or validity of the
sampling assumptions. Confidence certificates require externally justified bounds.
"""
from dataclasses import dataclass
import math
import numpy as np


def _array(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Expected finite values")
    return x


def _matched(*xs):
    out = tuple(_array(x) for x in xs)
    if not out[0].ndim or any(x.shape != out[0].shape for x in out[1:]):
        raise ValueError("Maps must share shape (..., features)")
    if out[0].shape[-1] == 0:
        raise ValueError("At least one feature is required")
    return out


def _unit(x, zero_tol):
    if zero_tol <= 0:
        raise ValueError("zero_tol must be positive")
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n >= zero_tol)


def directional_distance(g, h, zero_tol=1e-12):
    """L2 chord between normalized maps; zero maps have direction zero."""
    g, h = _matched(g, h)
    return np.linalg.norm(_unit(g, zero_tol)-_unit(h, zero_tol), axis=-1)


def group_sum(g, groups):
    """Signed group-sum alignment. Require a complete, disjoint partition."""
    g = _array(g)
    groups = [tuple(k) for k in groups]
    if not g.ndim or not groups or any(not k for k in groups):
        raise ValueError("Provide nonempty groups")
    flat = [i for k in groups for i in k]
    if (any(not isinstance(i, (int, np.integer)) for i in flat)
            or sorted(flat) != list(range(g.shape[-1]))):
        raise ValueError("Groups must partition all feature coordinates")
    return np.stack([g[..., list(k)].sum(axis=-1) for k in groups], axis=-1)


@dataclass(frozen=True)
class Admissibility:
    accepted: np.ndarray
    same_class: np.ndarray
    delta_probability: np.ndarray
    js_divergence: np.ndarray


def admissibility(p, q, probability_tolerance=.15, js_tolerance=.03):
    """Same argmax class, original-class probability tolerance and JSD in nats."""
    p, q = _matched(p, q)
    if p.shape[-1] < 2 or np.any(p < 0) or np.any(q < 0):
        raise ValueError("Expected probability vectors with >=2 classes")
    if not np.allclose(p.sum(-1), 1, rtol=1e-7, atol=1e-9) or not np.allclose(q.sum(-1), 1, rtol=1e-7, atol=1e-9):
        raise ValueError("Class probabilities must sum to 1")
    if probability_tolerance < 0 or js_tolerance < 0:
        raise ValueError("Nonnegative tolerances required")
    c = np.argmax(p, axis=-1)
    same = c == np.argmax(q, axis=-1)
    dp = np.abs(np.take_along_axis(p, c[...,None], -1)[...,0] - np.take_along_axis(q,c[...,None],-1)[...,0])
    mid = (p+q)/2
    def kl(a):
        ratio=np.divide(a,mid,out=np.ones_like(a),where=a>0)
        return np.sum(a*np.log(np.where(a>0,ratio,1)),axis=-1)
    js=np.maximum(0,(kl(p)+kl(q))/2)
    return Admissibility(same & (dp<=probability_tolerance) & (js<=js_tolerance), same, dp, js)


@dataclass(frozen=True)
class ERISummary:
    eri: float
    mean_distance: float
    coverage: float
    n_candidate: int
    n_accepted: int


def eri_index(distances, accepted=None):
    """Joint-admissible average. No imputation of undefined accepted scores."""
    d=np.asarray(distances,float)
    if accepted is None:
        accepted=np.ones(d.shape,bool)
    accepted=np.asarray(accepted,bool)
    if accepted.shape!=d.shape:
        raise ValueError("Admissibility mask shape mismatch")
    n=d.size;k=int(accepted.sum());a=d[accepted]
    if np.any(~np.isfinite(a)) or np.any(a<0) or np.any(a>2+1e-12):
        raise ValueError("Accepted distance undefined or outside [0,2]")
    delta=float(a.mean()) if k else math.nan
    return ERISummary(1/(1+delta),delta,k/n if n else math.nan,n,k)


@dataclass(frozen=True)
class Components:
    N: np.ndarray
    P: np.ndarray
    M: np.ndarray
    Mp: np.ndarray


def quadratic_components(a1,a2,b1,b2):
    """Original four-call unbiased quadratic components, conditional on independent calls."""
    a1,a2,b1,b2=_matched(a1,a2,b1,b2)
    m=np.sum(a1*a2,axis=-1);mp=np.sum(b1*b2,axis=-1)
    p=np.sum((a1+a2)*(b1+b2),axis=-1)/4
    return Components(m+mp-2*p,p,m,mp)


@dataclass(frozen=True)
class Corrected:
    distance: np.ndarray
    cosine: np.ndarray
    defined: np.ndarray
    clipped: np.ndarray


def corrected_distance(components):
    """Undefined nonpositive denominators remain NaN. Preserve unclipped cosine/flags."""
    p,m,mp=np.broadcast_arrays(_array(components.P),_array(components.M),_array(components.Mp))
    valid=(m>0)&(mp>0)
    den=np.sqrt(np.maximum(m,0))*np.sqrt(np.maximum(mp,0))
    c=np.divide(p,den,out=np.full_like(p,np.nan),where=valid)
    return Corrected(np.sqrt(2-2*np.clip(c,-1,1)),c,valid,valid&(np.abs(c)>1))


@dataclass(frozen=True)
class Relative:
    value: float
    defined: bool
    negative_numerator: bool


def pooled_relative(components):
    """Frozen pooled relative target; negative aggregate numerator is flagged."""
    n,m=np.broadcast_arrays(_array(components.N),_array(components.M))
    if n.size==0:
        return Relative(math.nan,False,False)
    n=float(n.mean());m=float(m.mean())
    return Relative(math.sqrt(max(0,n)/m) if m>0 else math.nan,m>0,n<0)


@dataclass(frozen=True)
class DistanceInterval:
    lower: float
    upper: float
    radius: float
    positive_norm_certified: bool


def directional_interval(mean_p,mean_m,mean_mp,quadruples,norm_bound,alpha=.05):
    """Bounded-call fixed-comparison CI via three Hoeffding intervals.

    Quadruples must be independent, fixed-budget, fixed comparison, and all calls
    bounded by the *known* norm_bound. No data-dependent bound selection.
    """
    r=int(quadruples);B=float(norm_bound)
    if r!=quadruples or r<1 or B<=0 or not 0<alpha<1:
        raise ValueError("Require positive count/bound and 0<alpha<1")
    p,m,mp=map(float,_array([mean_p,mean_m,mean_mp]));e=B*B*math.sqrt(2*math.log(6/alpha)/r)
    if m-e<=0 or mp-e<=0:
        return DistanceInterval(0.,2.,e,False)
    lo=math.sqrt((m-e)*(mp-e));hi=math.sqrt((m+e)*(mp+e))
    candidates=[a/b for a in [p-e,p+e] for b in [lo,hi]]
    c0=max(-1.,min(candidates));c1=min(1.,max(candidates))
    if c0>c1:  # observed components incompatible with a feasible cosine on this box
        return DistanceInterval(0.,2.,e,False)
    return DistanceInterval(math.sqrt(2-2*c1),math.sqrt(2-2*c0),e,True)


def gram_alignment_bound(g,h,P,P_alt):
    """Alignment perturbation bound; 2 denotes a vacuous directional bound."""
    g,h=_matched(g,h);P=_array(P);P_alt=_array(P_alt)
    if g.ndim!=1 or P.ndim!=2 or P_alt.ndim!=2 or P.shape[1]!=len(g) or P_alt.shape[1]!=len(g):
        raise ValueError("Expected one pair and alignment matrices with same input dimension")
    a=np.linalg.norm(P@g)**2;b=np.linalg.norm(P@h)**2
    if a<=0 or b<=0:return 2.
    e=np.linalg.norm(P_alt.T@P_alt-P.T@P,ord=2)
    eta=e*max(np.dot(g,g)/a,np.dot(h,h)/b)
    return min(2.,2*math.sqrt(eta/(1-eta))) if eta<1 else 2.


def stage_alpha(alpha,stage):
    """Summable error allocation for predeclared fixed-stage certificates."""
    if not 0<alpha<1 or int(stage)!=stage or stage<1:
        raise ValueError("Require 0<alpha<1 and positive integer stage")
    return 6*alpha/(math.pi**2*stage**2)


def bennett_log_factor(q_stat,tau,variance_bound,centered_upper,bet):
    """One conditional evidence factor in log scale; valid bounds must be predictable."""
    q,t,v,c,l=map(float,_array([q_stat,tau,variance_bound,centered_upper,bet]))
    if v<0 or c<=0 or l<0:raise ValueError("Invalid envelope or bet")
    return l*(q-t)-v/c**2*(math.expm1(l*c)-l*c)


def sign_log_factor(q_stat,bet):
    """Exact-law null only; NOT a test for arbitrary equal population means."""
    q,b=map(float,_array([q_stat,bet]))
    if not 0<=b<1:raise ValueError("Sign bet must be in [0,1)")
    return math.log1p(b*np.sign(q))
