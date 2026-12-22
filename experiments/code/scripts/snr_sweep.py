"""Test 1 of ANALYSIS_PLAN_snr.md: controlled SNR sweep."""
import numpy as np, pandas as pd, json
from scipy.stats import kendalltau
D, P, LABS = 2000, 150, 200; rng = np.random.default_rng(2027)
COS = {'det_hi': 0.80, 'det_lo': 0.60, 'sto_hi': 0.90, 'sto_lo': 0.70}; NAMES = list(COS)
def pair_mu(c):
    u = rng.standard_normal(D); u /= np.linalg.norm(u); v = rng.standard_normal(D); v -= v @ u * u; v /= np.linalg.norm(v)
    return u, c * u + np.sqrt(1 - c * c) * v
def run(rho1, spec, mult):
    # per-call noise: Cov = Sigma/n with tr(Sigma)/n = 1/rho (|mu|=1); anisotropic: power-law spectrum
    lam = np.ones(D) if spec == 'iso' else (np.arange(1, D + 1) ** -1.0); lam = lam / lam.sum() / (rho1 * mult)
    sd = np.sqrt(lam); out = {}
    for nm, c in COS.items():
        sto = nm.startswith('sto'); est = {k: [] for k in ['one', 'avg', 'corr', 'clip', 'undef']}
        for _ in range(P):
            mu, mup = pair_mu(c)
            e = (lambda: rng.standard_normal(D) * sd) if sto else (lambda: np.zeros(D))
            A1, A2, B1, B2 = mu + e(), mu + e(), mup + e(), mup + e()
            un = lambda a: a / np.linalg.norm(a)
            est['one'].append(np.linalg.norm(un(A1) - un(B1))); est['avg'].append(np.linalg.norm(un(A1 + A2) - un(B1 + B2)))
            den, den2 = A1 @ A2, B1 @ B2; cr = 0.25 * (A1 @ B1 + A1 @ B2 + A2 @ B1 + A2 @ B2)
            if den <= 0 or den2 <= 0: est['undef'].append(1); est['corr'].append(np.nan); est['clip'].append(0); continue
            ch = cr / np.sqrt(den * den2); est['undef'].append(0); est['clip'].append(int(abs(ch) > 1)); est['corr'].append(np.sqrt(2 - 2 * np.clip(ch, -1, 1)))
        out[nm] = {k: np.nanmean(v) for k, v in est.items()}
    return out
rows = []
for spec in ['iso', 'aniso']:
    for rho1 in [0.25, 0.5, 1, 2, 4, 8, 16, 64]:
        truth = np.array([np.sqrt(2 - 2 * COS[n]) for n in NAMES]); taus = {k: [] for k in ['one', 'avg', 'corr']}; tauAB = {k: [] for k in ['one', 'avg', 'corr']}; agg = []
        for lab in range(LABS // 10):          # 20 replicate labs per cell (compute budget); each lab: 150 pairs per explainer
            a, b = run(rho1, spec, 1), run(rho1, spec, 16)
            for k in taus:
                sa = np.array([a[n][k] for n in NAMES]); sb = np.array([b[n][k] for n in NAMES])
                taus[k].append(kendalltau(sa, truth)[0]); tauAB[k].append(kendalltau(sa, sb)[0])
            agg.append(a)
        k_avg = 1 / (1 + 1 / (2 * rho1)); pred_bias = {n: (np.sqrt(2 - 2 * k_avg * COS[n]) - np.sqrt(2 - 2 * COS[n])) if n.startswith('sto') else 0 for n in NAMES}
        for n in ['sto_hi', 'sto_lo']:
            t = np.sqrt(2 - 2 * COS[n]); A = pd.DataFrame([g[n] for g in agg])
            rows.append(dict(spec=spec, rho1=rho1, expl=n, bias_avg=A['avg'].mean() - t, pred_bias_avg=pred_bias[n], sd_avg=A['avg'].std(), mse_avg=((A['avg'] - t) ** 2).mean(),
                             bias_corr=A['corr'].mean() - t, sd_corr=A['corr'].std(), mse_corr=((A['corr'] - t) ** 2).mean(), clip=A['clip'].mean(), undef=A['undef'].mean(),
                             tau_truth_one=np.mean(taus['one']), tau_truth_avg=np.mean(taus['avg']), tau_truth_corr=np.mean(taus['corr']),
                             tauAB_one=np.mean(tauAB['one']), tauAB_avg=np.mean(tauAB['avg']), tauAB_corr=np.mean(tauAB['corr']),
                             pred_avg_flip=bool(k_avg * COS['sto_hi'] < COS['det_hi'] or k_avg * COS['sto_lo'] < COS['det_lo'])))
        print(spec, rho1, 'done', flush=True)
R = pd.DataFrame(rows); R.to_csv('results/tables/snr_sweep.csv', index=False); pd.set_option('display.width', 250)
print(R.round(3).to_string(index=False))
