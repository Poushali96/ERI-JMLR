import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score
d = pd.read_csv('results/T_validation/raw.csv'); d = d[d.compat == 1]; rng = np.random.default_rng(0); B = 2000
lo = max(d[d.type == 'switch'].dx.quantile(.05), d[d.type != 'switch'].dx.quantile(.05)); hi = min(d[d.type == 'switch'].dx.quantile(.95), d[d.type != 'switch'].dx.quantile(.95))
q = d[(d.dx >= lo) & (d.dx <= hi)].copy(); q['y'] = (q.type == 'switch').astype(int)
SC = ['d_Saliency', 'd_IG', 'd_GradxInput', 'd_SmoothGrad', 'davg_SmoothGrad', 'dcorr_SmoothGrad', 'd_Random', 'dx', 'ev']
def auc(g, c): return roc_auc_score(g.y, g[c]) if g.y.nunique() == 2 and g[c].nunique() > 1 else np.nan
out = {'dx_range': [lo, hi], 'n': int(len(q)), 'n_by_type': q.type.value_counts().to_dict(), 'ev_mean_by_type': q.groupby('type').ev.mean().to_dict(), 'adm_by_type': d.groupby('type').adm.mean().to_dict()}
est = {c: np.mean([auc(g, c) for _, g in q.groupby('seed')]) for c in SC}
boots = {c: [] for c in SC}
for _ in range(B):
    vals = {c: [] for c in SC}
    for s, g in q.groupby('seed'):
        gg = g.iloc[rng.integers(0, len(g), len(g))]   # one event transition per sequence: sequence-level resampling
        for c in SC: vals[c].append(auc(gg, c))
    for c in SC: boots[c].append(np.nanmean(vals[c]))
tests = {}
for c in SC:
    b = np.array(boots[c]); out[c] = dict(auc=est[c], ci=np.nanpercentile(b, [2.5, 97.5]).tolist(), per_seed=[round(auc(g, c), 3) for _, g in q.groupby('seed')])
for c in ['d_Saliency', 'd_IG', 'd_GradxInput']:
    b = np.array(boots[c]); dd = b - np.array(boots['dx'])
    tests[f'auc_{c}'] = min(1, 2 * min((b <= .5).mean(), (b >= .5).mean()) + 1 / B); tests[f'vs_placebo_{c}'] = min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()) + 1 / B)
    out[c]['minus_placebo'] = est[c] - est['dx']; out[c]['minus_placebo_ci'] = np.percentile(dd, [2.5, 97.5]).tolist()
k = list(tests); ps = np.array([tests[x] for x in k]); o = np.argsort(ps); run = 0; out['holm'] = {}
for j, i in enumerate(o): run = max(run, min(1, (len(ps) - j) * ps[i])); out['holm'][k[i]] = run
out['sn_SmoothGrad'] = float(q.sn_SmoothGrad.mean()); out['clip_SmoothGrad'] = float(q.clip_SmoothGrad.mean())
json.dump(out, open('results/tables/T_validation.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=0, default=lambda x: round(float(x), 3)))
