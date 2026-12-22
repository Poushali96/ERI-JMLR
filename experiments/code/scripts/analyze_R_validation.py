import numpy as np, pandas as pd, json
d = pd.read_csv('results/R_validation/raw.csv'); q = d[(d.compatW == 1) & (d.compatX == 1)]; rng = np.random.default_rng(0); B = 2000
out = {'n': int(len(q)), 'coverage_matched': float(len(q) / len(d)), 'admW': float(d.admW.mean()), 'admX': float(d.admX.mean()),
       'groupshare': {k: float(q[f'groupshare_{k}'].mean()) for k in ['ref', 'W', 'X']}}
tests = {}
for e in ['Saliency', 'IG', 'GradxInput', 'Random', 'Constant']:
    def stats(g):
        uW, pW, uX, pX = g[f'du_W_{e}'].mean(), g[f'dp_W_{e}'].mean(), g[f'du_X_{e}'].mean(), g[f'dp_X_{e}'].mean()
        rW = pW / uW if uW > 0 else np.nan; rX = pX / uX if uX > 0 else np.nan
        return np.array([uW, pW, uX, pX, rW, rX, rX - rW, pX - pW])
    est = np.mean([stats(g) for _, g in q.groupby('seed')], 0); per = [stats(g) for _, g in q.groupby('seed')]
    bs = np.array([np.nanmean([stats(g.iloc[rng.integers(0, len(g), len(g))]) for _, g in q.groupby('seed')], 0) for _ in range(B)])
    ci = lambda j: np.nanpercentile(bs[:, j], [2.5, 97.5]).round(3).tolist()
    out[e] = dict(du_W=est[0], dp_W=est[1], du_X=est[2], dp_X=est[3], r_W=est[4], r_X=est[5], rX_minus_rW=est[6], rX_minus_rW_ci=ci(6), dpX_minus_dpW=est[7], dpX_minus_dpW_ci=ci(7),
                  r_W_seeds=[round(p[4], 3) for p in per], r_X_seeds=[round(p[5], 3) for p in per],
                  within_share_shift=float((q[f'within_share_W_{e}'] - q[f'within_share_ref_{e}']).abs().mean()))
    if e in ['Saliency', 'IG', 'GradxInput']:
        for j, nm in ((6, 'ratio'), (7, 'dproj')):
            b = bs[:, j]; tests[f'{nm}_{e}'] = min(1, 2 * min(np.nanmean(b <= 0), np.nanmean(b >= 0)) + 1 / B)
k = list(tests); ps = np.array([tests[x] for x in k]); o = np.argsort(ps); run = 0; out['holm'] = {}
for j, i in enumerate(o): run = max(run, min(1, (len(ps) - j) * ps[i])); out['holm'][k[i]] = run
json.dump(out, open('results/tables/R_validation.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=0, default=lambda x: round(float(x), 3)).replace('\n', ' '))
