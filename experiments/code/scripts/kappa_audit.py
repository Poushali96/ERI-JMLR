"""Audit of Proposition 4.3: exact moment identity vs expected cosine; effective dimension; rho-hat uncertainty."""
import numpy as np; rng = np.random.default_rng(7); out = []
def sim(D, rho_avg, c=0.8, R=20000, spec='iso'):
    lam = np.ones(D) if spec == 'iso' else np.arange(1, D + 1) ** -1.0
    lam = lam / lam.sum() / rho_avg                    # tr(Cov of averaged map) = 1/rho_avg, |mu| = 1
    u = np.zeros(D); u[0] = 1; v = np.zeros(D); v[min(1, D - 1)] = 1
    mu, mup = u, (c * u + np.sqrt(1 - c * c) * v) if D > 1 else u * c
    A = mu + rng.standard_normal((R, D)) * np.sqrt(lam); B = mup + rng.standard_normal((R, D)) * np.sqrt(lam)
    cos = (A * B).sum(1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
    ratio = (A * B).sum(1).mean() / np.sqrt((A * A).sum(1).mean() * (B * B).sum(1).mean())
    kappa = 1 / (1 + 1 / rho_avg); cmu = mu @ mup / np.linalg.norm(mu) / np.linalg.norm(mup)
    Deff = lam.sum() ** 2 / (lam ** 2).sum()
    return dict(D=D, spec=spec, rho_avg=rho_avg, Deff=round(Deff, 1), kappa_c=round(kappa * cmu, 4), moment_ratio=round(ratio, 4), E_cos=round(cos.mean(), 4), gap=round(cos.mean() - kappa * cmu, 4))
for D in [1, 2, 10, 100, 2000]:
    for r in [0.5, 2, 8]:
        out.append(sim(D, r))
for r in [0.5, 2, 8]: out.append(sim(2000, r, spec='power'))
import pandas as pd; pd.set_option('display.width', 200); print(pd.DataFrame(out).to_string(index=False))
# rho-hat from two calls of n: rho_hat = 2/sn_rel^2 - 1 (per-call), sn_rel = |A1-A2|/|A1|
print('\nrho-hat (per call) from one pair of calls: median and 10-90% of rho_hat/rho')
for D, spec in [(10, 'iso'), (100, 'iso'), (2000, 'iso'), (2000, 'power')]:
    for rho in [0.25, 1, 4, 20]:
        lam = (np.ones(D) if spec == 'iso' else np.arange(1, D + 1) ** -1.0); lam = lam / lam.sum() / rho
        mu = np.zeros(D); mu[0] = 1; R = 20000
        A1 = mu + rng.standard_normal((R, D)) * np.sqrt(lam); A2 = mu + rng.standard_normal((R, D)) * np.sqrt(lam)
        sn = np.linalg.norm(A1 - A2, axis=1) / np.linalg.norm(A1, axis=1); rh = np.clip(2 / sn ** 2 - 1, 1e-3, None)
        q = np.quantile(rh / rho, [.1, .5, .9]).round(2); print(f'D={D:5d} {spec:5s} rho={rho:5}: {q.tolist()}  frac rho_hat<=0.001: {(2/sn**2-1<=1e-3).mean():.3f}')
