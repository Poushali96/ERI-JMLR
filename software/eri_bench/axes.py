"""Axis-specific wrappers for precomputed maps. Joint-admissible aggregation."""
from dataclasses import dataclass
import numpy as np
from . import evaluate_pairs, Result

@dataclass(frozen=True)
class AxisResult:
    axis: str
    protocol: str
    result: Result
    def to_dict(self):
        return dict(axis=self.axis,protocol=self.protocol,aggregation="joint_admissible",**self.result.to_dict())

def stability(original,perturbed,p,q,*,epsilon,input_distances,**kwargs):
    """ERI-S: bounded input perturbations of a fixed model."""
    d=np.asarray(input_distances,float)
    if not np.isfinite(epsilon) or epsilon<0 or d.shape!=(len(original),) or not np.isfinite(d).all() or np.any(d<0) or np.any(d>epsilon+1e-12):
        raise ValueError("Require finite distances within epsilon")
    return AxisResult("S","bounded_input_perturbation",evaluate_pairs(original,perturbed,p,q,**kwargs))

def redundancy(exact_reference,mixed,p,q,*,groups,alpha_mix,**kwargs):
    """ERI-R: C_1 versus C_alpha, with a declared signed group-sum partition."""
    if groups is None or not np.isfinite(alpha_mix) or not 0<=alpha_mix<=1:
        raise ValueError("Declare partition and mixing strength")
    return AxisResult("R",f"exact_redundancy_vs_mix_{alpha_mix:g}",evaluate_pairs(exact_reference,mixed,p,q,groups=groups,**kwargs))

def distribution(original,shifted,p,q,*,shift,**kwargs):
    """ERI-D: paired inputs under a declared distribution transformation."""
    if not isinstance(shift,str) or not shift.strip():
        raise ValueError("Declare shift protocol")
    return AxisResult("D",shift,evaluate_pairs(original,shifted,p,q,**kwargs))

def model_evolution(before,after,p,q,*,input_ids_before,input_ids_after,**kwargs):
    """ERI-M: same input identifiers under different model versions."""
    if len(input_ids_before)!=len(before) or list(input_ids_before)!=list(input_ids_after):
        raise ValueError("Model comparisons must use identical input IDs")
    return AxisResult("M","fixed_input_model_transition",evaluate_pairs(before,after,p,q,**kwargs))

def temporal(maps,probabilities,*,subjects,times,**kwargs):
    """ERI-T: consecutive supplied observations within each subject.
    Caller ensures no omitted windows and other protocol eligibility.
    """
    maps=np.asarray(maps,float); p=np.asarray(probabilities,float)
    if len(maps)!=len(p) or len(subjects)!=len(maps) or len(times)!=len(maps):
        raise ValueError("Observation metadata mismatch")
    prev={}; left=[]; right=[]
    for i,(s,t) in enumerate(zip(subjects,times)):
        if s in prev:
            j=prev[s]
            if not t>times[j]: raise ValueError("Times must increase within subject")
            left.append(j); right.append(i)
        prev[s]=i
    if not left: raise ValueError("No within-subject transitions")
    return AxisResult("T","consecutive_within_subject",evaluate_pairs(maps[left],maps[right],p[left],p[right],**kwargs))
