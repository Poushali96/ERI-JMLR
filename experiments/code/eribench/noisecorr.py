"""Noise-corrected stability estimators for stochastic (sample-averaging) explainers.

Model: an explainer averages n i.i.d. draws, Phi(x) = (1/n) sum_i phi(x, xi_i),
with E phi = mu(x) and Cov phi = Sigma(x); different calls use independent draws,
and the admissibility of x' depends only on the model, not on the explainer's noise.
For independent calls,
    E||Phi(x) - Phi(x')||^2 = ||mu(x) - mu(x')||^2 + (tr Sigma(x) + tr Sigma(x')) / n
    E||Phi_1(x) - Phi_2(x)||^2 = 2 tr Sigma(x) / n
    E<Phi_i(x), Phi_j(x')>     = <mu(x), mu(x')>        (i, j independent calls)
Given two independent calls at x (A1, A2) and at x' (B1, B2), per pair:
    num  = mean_{i,j} ||Ai - Bj||^2 - ||A1-A2||^2/2 - ||B1-B2||^2/2   unbiased for ||mu - mu'||^2
    den  = <A1, A2>                                                    unbiased for ||mu||^2
    den2 = <B1, B2>                                                    unbiased for ||mu'||^2
    cross= mean_{i,j} <Ai, Bj>                                         unbiased for <mu, mu'>
Estimators (both are ratios, hence consistent but not unbiased):
  * corrected relative sensitivity  R_hat = sqrt(sum num / sum den)  (population ratio over pairs)
  * corrected ERI distance per pair d_hat = sqrt(2 - 2 c_hat), c_hat = cross / sqrt(den * den2)
Failures are reported, never silently imputed:
  den <= 0 or den2 <= 0  -> c_hat undefined (e.g. Random control, whose mean map is 0)
  |c_hat| > 1            -> clipped to [-1, 1] and flagged
  sum num < 0            -> R_hat reported as 0 and flagged; sum den <= 0 -> R_hat undefined
Raw (toolkit-style) relative sensitivity uses one call each: ||A1 - B1|| / ||A1||.
"""
import math
import torch


def flat(a):
    return a.flatten(1)


def pair_terms(A1, A2, B1, B2):
    A1, A2, B1, B2 = map(flat, (A1, A2, B1, B2))
    sq = lambda u, v: ((u - v) ** 2).sum(1)
    ip = lambda u, v: (u * v).sum(1)
    D2 = 0.25 * (sq(A1, B1) + sq(A1, B2) + sq(A2, B1) + sq(A2, B2))
    Sx, Sxp = 0.5 * sq(A1, A2), 0.5 * sq(B1, B2)
    den, den2 = ip(A1, A2), ip(B1, B2)
    cross = 0.25 * (ip(A1, B1) + ip(A1, B2) + ip(A2, B1) + ip(A2, B2))
    ok = (den > 0) & (den2 > 0)
    c = torch.where(ok, cross / torch.sqrt(torch.where(ok, den * den2, torch.ones_like(den))),
                    torch.full_like(den, float("nan")))
    clipped = ok & (c.abs() > 1)
    d_corr = torch.sqrt(2 - 2 * c.clamp(-1, 1))
    return {"num": D2 - Sx - Sxp,                       # unbiased ||mu(x)-mu(x')||^2
            "den": den,                                 # unbiased ||mu(x)||^2
            "den2": den2,                               # unbiased ||mu(x')||^2
            "cross": cross,                             # unbiased <mu(x), mu(x')>
            "d_corr": d_corr,                           # corrected ERI distance (nan if undefined)
            "d_corr_undefined": (~ok).float(), "d_corr_clipped": clipped.float(),
            "raw_rel": (A1 - B1).norm(dim=1) / A1.norm(dim=1).clamp_min(1e-12),
            "sn_rel": (A1 - A2).norm(dim=1) / A1.norm(dim=1).clamp_min(1e-12),
            "noise_sq": Sx + Sxp}


def corrected_relative(num, den):
    """Population ratio estimator over pairs. Returns (value, status) with status in
    {'ok', 'negative_numerator', 'nonpositive_denominator'}; never imputes silently."""
    N, M = float(sum(num)), float(sum(den))
    if not M > 0:
        return float("nan"), "nonpositive_denominator"
    if N < 0:
        return 0.0, "negative_numerator"
    return math.sqrt(N / M), "ok"
