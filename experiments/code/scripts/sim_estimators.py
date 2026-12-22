"""Monte-Carlo check of the noise-corrected estimators (CPU only).

Model: a call is Phi(x) = mu(x) + mean of n i.i.d. noise vectors (dimension D).
Signal-to-noise per call: snr = ||mu||^2 / (tr Sigma / n).
For pairs (x, x') with a known true cosine c between mu(x) and mu(x') we compare,
at EQUAL compute (two calls per input):
  raw_rel   ||A1-B1|| / ||A1||                    (toolkit, one call each)
  avg_rel   ||Abar-Bbar|| / ||Abar||              (average the two calls: n_eff = 2n)
  corr_rel  sqrt(sum N / sum M)                   (Proposition 4.2, ratio of sums over pairs)
  raw_d     d(A1, B1)                             (ERI distance, one call each)
  avg_d     d(Abar, Bbar)
  corr_d    sqrt(2 - 2 c_hat), c_hat = P / sqrt(M M')  (corrected ERI distance, per pair)
against the targets R_inf = ||mu-mu'||/||mu|| and d_inf = ||u(mu)-u(mu')||.
Also: bootstrap-CI coverage of corr_rel over pairs, and estimator failure rates.

Usage: python scripts/sim_estimators.py [--reps 400] [--pairs 200]
"""
import argparse, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=300)
ap.add_argument("--pairs", type=int, default=150)
ap.add_argument("--D", type=int, default=3072)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "sim"))
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(0)


def pair_batch(m, D, c, snr, aniso):
    """m pairs; ||mu||=1 for x; mu' has cosine c with mu and norm in [0.8,1.25]."""
    mu = rng.standard_normal((m, D)); mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    z = rng.standard_normal((m, D)); z -= (z * mu).sum(1, keepdims=True) * mu
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    mup = (c * mu + np.sqrt(1 - c ** 2) * z) * rng.uniform(.8, 1.25, (m, 1))
    tr = 1.0 / snr                              # tr(Sigma)/n with ||mu||=1
    if aniso:                                   # noise concentrated on 5% of coordinates, heavy tails
        w = np.zeros(D); w[: D // 20] = 1; w /= w.sum()
        draw = lambda: rng.standard_t(3, (m, D)) / np.sqrt(3) * np.sqrt(w * tr)
    else:
        draw = lambda: rng.standard_normal((m, D)) * np.sqrt(tr / D)
    A1, A2, B1, B2 = mu + draw(), mu + draw(), mup + draw(), mup + draw()
    return mu, mup, A1, A2, B1, B2


def unit(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


rows = []
for aniso in [False, True]:
    for c in [0.3, 0.7, 0.95]:
        for snr in [0.25, 0.5, 1, 2, 4, 16]:
            stats = {k: [] for k in ["raw_rel", "avg_rel", "corr_rel", "raw_d", "avg_d", "corr_d", "cover",
                                     "fail_M", "fail_neg", "clip_c", "R_inf", "d_inf"]}
            for _ in range(a.reps):
                mu, mup, A1, A2, B1, B2 = pair_batch(a.pairs, a.D, c, snr, aniso)
                n2 = lambda v: (v ** 2).sum(1)
                ip = lambda u, v: (u * v).sum(1)
                N = .25 * (n2(A1 - B1) + n2(A1 - B2) + n2(A2 - B1) + n2(A2 - B2)) - .5 * n2(A1 - A2) - .5 * n2(B1 - B2)
                M, Mp = ip(A1, A2), ip(B1, B2)
                Pp = .25 * (ip(A1, B1) + ip(A1, B2) + ip(A2, B1) + ip(A2, B2))
                R_inf = np.sqrt(n2(mu - mup).sum() / n2(mu).sum())          # population (ratio of sums) target
                d_true = np.linalg.norm(unit(mu) - unit(mup), axis=1)
                Ab, Bb = (A1 + A2) / 2, (B1 + B2) / 2
                cr = np.sqrt(max(N.sum(), 0) / M.sum()) if M.sum() > 0 else np.nan
                # bootstrap CI of the ratio estimator over pairs
                idx = rng.integers(0, a.pairs, (200, a.pairs))
                bs = np.sqrt(np.clip(N[idx].sum(1), 0, None) / M[idx].sum(1))
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                ok = (M > 0) & (Mp > 0)
                ch = np.where(ok, Pp / np.sqrt(np.where(ok, M * Mp, 1)), np.nan)
                stats["clip_c"].append(np.nanmean(np.abs(ch) > 1))
                ch = np.clip(ch, -1, 1)
                stats["raw_rel"].append((np.linalg.norm(A1 - B1, axis=1) / np.linalg.norm(A1, axis=1)).mean())
                stats["avg_rel"].append((np.linalg.norm(Ab - Bb, axis=1) / np.linalg.norm(Ab, axis=1)).mean())
                stats["corr_rel"].append(cr); stats["cover"].append(lo <= R_inf <= hi)
                stats["raw_d"].append(np.linalg.norm(unit(A1) - unit(B1), axis=1).mean())
                stats["avg_d"].append(np.linalg.norm(unit(Ab) - unit(Bb), axis=1).mean())
                stats["corr_d"].append(np.nanmean(np.sqrt(2 - 2 * ch)))
                stats["fail_M"].append(1 - ok.mean()); stats["fail_neg"].append((N < 0).mean())
                stats["R_inf"].append(R_inf); stats["d_inf"].append(d_true.mean())
            S = {k: np.array(v, float) for k, v in stats.items()}
            r = dict(noise="heavy-tailed sparse" if aniso else "isotropic", cos=c, snr=snr,
                     R_inf=S["R_inf"].mean(), d_inf=S["d_inf"].mean())
            for k, tgt in [("raw_rel", "R_inf"), ("avg_rel", "R_inf"), ("corr_rel", "R_inf"),
                           ("raw_d", "d_inf"), ("avg_d", "d_inf"), ("corr_d", "d_inf")]:
                r[k + "_bias"] = np.nanmean(S[k] - S[tgt]); r[k + "_sd"] = np.nanstd(S[k])
            r.update(cover=S["cover"].mean(), fail_M=S["fail_M"].mean(), fail_neg=S["fail_neg"].mean(),
                     clip_c=S["clip_c"].mean())
            rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(a.out, "sim_estimators.csv"), index=False)
print("SIM_DONE")
