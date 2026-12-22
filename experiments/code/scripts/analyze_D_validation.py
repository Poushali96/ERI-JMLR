import numpy as np, pandas as pd, json
from scipy.stats import spearmanr
d = pd.read_csv('results/D_validation/raw.csv'); rng = np.random.default_rng(0); B = 2000
DET = ['Saliency', 'IG', 'GradxInput']; SC = [f'd_{e}' for e in DET] + [f'rel_{e}' for e in DET] + [f'raw_{e}' for e in DET] + ['d_SmoothGrad', 'davg_SmoothGrad', 'dcorr_SmoothGrad', 'dx']
out = {}; tests = {}
for sh, g0 in d.groupby('shift'):
    q = d[(d['shift'] == sh) & (d.adm == 1)]; res = dict(coverage=float(g0.adm.mean()), n=int(len(q)), n_per_seed=q.groupby('seed').size().tolist(), ev_mean=float(q.ev_tv.mean()), pred_change=float(g0.pred_change.mean()))
    def rho(g, c): return spearmanr(g[c], g.ev_tv)[0] if g[c].nunique() > 1 else np.nan
    est = {c: np.nanmean([rho(g, c) for _, g in q.groupby('seed')]) for c in SC}
    bs = {c: [] for c in SC}
    for _ in range(B):
        v = {c: [] for c in SC}
        for s, g in q.groupby('seed'):
            gg = g.iloc[rng.integers(0, len(g), len(g))]
            for c in SC: v[c].append(rho(gg, c))
        for c in SC: bs[c].append(np.nanmean(v[c]))
    for c in SC:
        b = np.array(bs[c]); res[c] = dict(rho=est[c], ci=np.nanpercentile(b, [2.5, 97.5]).round(3).tolist())
    for e in DET:
        dd = np.array(bs[f'd_{e}']) - np.array(bs['dx']); res[f'd_{e}']['minus_placebo'] = est[f'd_{e}'] - est['dx']; res[f'd_{e}']['minus_placebo_ci'] = np.nanpercentile(dd, [2.5, 97.5]).round(3).tolist()
        tests[f'{sh}_{e}'] = min(1, 2 * min(np.nanmean(dd <= 0), np.nanmean(dd >= 0)) + 1 / B)
    res['clip_SmoothGrad'] = float(q.clip_SmoothGrad.mean()); res['undef_SmoothGrad'] = float(q.undef_SmoothGrad.mean()); res['sn_ratio_SmoothGrad'] = float(q.sn_SmoothGrad.mean() / q.d_SmoothGrad.mean())
    res['inconclusive'] = bool(min(res['n_per_seed']) < 30); out[sh] = res
k = list(tests); ps = np.array([tests[x] for x in k]); o = np.argsort(ps); run = 0; out['holm'] = {}
for j, i in enumerate(o): run = max(run, min(1, (len(ps) - j) * ps[i])); out['holm'][k[i]] = run
json.dump(out, open('results/tables/D_validation.json', 'w'), indent=1, default=float)
for sh in [s for s in out if s != 'holm']:
    r = out[sh]; print(sh, 'cov', round(r['coverage'], 2), 'n', r['n'], ' '.join(f"{c}:{r[c]['rho']:.2f}{r[c]['ci']}" for c in ['d_Saliency', 'd_IG', 'd_GradxInput', 'rel_IG', 'raw_IG', 'd_SmoothGrad', 'davg_SmoothGrad', 'dcorr_SmoothGrad', 'dx']))
    print('   minus placebo:', {e: (round(r[f'd_{e}']['minus_placebo'], 2), r[f'd_{e}']['minus_placebo_ci']) for e in DET}, 'clipSG', round(r['clip_SmoothGrad'], 3), 'SN/d', round(r['sn_ratio_SmoothGrad'], 2))
print('holm', {k: round(v, 4) for k, v in out['holm'].items()})
