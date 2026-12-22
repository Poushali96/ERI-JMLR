import numpy as np, pandas as pd, json
from scipy.stats import spearmanr
d = pd.read_csv('results/M_validation/raw.csv'); rng = np.random.default_rng(0); B = 2000; out = {}
EX = ['Saliency', 'IG', 'GradxInput', 'SmoothGrad', 'Random', 'Constant']; tests = {}
for pop, mask in [('compat', d.compat == 1), ('adm', d.adm == 1)]:
    q = d[mask]; res = {}
    for e in EX:
        per = q.groupby('seed').apply(lambda g: pd.Series(dict(AA=g[f'dAA_{e}'].mean(), AB=g[f'dAB_{e}'].mean(), AC=g[f'dAC_{e}'].mean(), diff=(g[f'dAC_{e}'] - g[f'dAB_{e}']).mean(), rho=spearmanr(g[f'dAC_{e}'], g.ev_change)[0], n=len(g))))
        bd, br = [], []
        for _ in range(B):
            dd, rr = [], []
            for s, g in q.groupby('seed'):
                ii = rng.integers(0, len(g), len(g)); gg = g.iloc[ii]
                dd.append((gg[f'dAC_{e}'] - gg[f'dAB_{e}']).mean()); rr.append(spearmanr(gg[f'dAC_{e}'], gg.ev_change)[0])
            bd.append(np.mean(dd)); br.append(np.nanmean(rr))
        bd, br = np.array(bd), np.array(br)
        res[e] = dict(AA=per.AA.mean(), AB=per.AB.mean(), AC=per.AC.mean(), diff=per['diff'].mean(), diff_sd_seeds=per['diff'].std(), diff_min_seed=per['diff'].min(), diff_ci=np.percentile(bd, [2.5, 97.5]).tolist(),
                      rho=per.rho.mean(), rho_seeds=per.rho.round(2).tolist(), rho_ci=np.nanpercentile(br, [2.5, 97.5]).tolist(), n=int(per.n.sum()))
        if pop == 'compat' and e in EX[:3]:
            tests[f'diff_{e}'] = min(1, 2 * min((bd <= 0).mean(), (bd >= 0).mean()) + 1 / B); tests[f'rho_{e}'] = min(1, 2 * min((br <= 0).mean(), (br >= 0).mean()) + 1 / B)
    if pop == 'compat':
        sg = q.groupby('seed').apply(lambda g: pd.Series(dict(one=spearmanr(g.dAC_SmoothGrad, g.ev_change)[0], avg=spearmanr(g.dAC_avg_SmoothGrad, g.ev_change)[0], corr=spearmanr(g.dAC_corr_SmoothGrad, g.ev_change)[0], clip=g.clip_SmoothGrad.mean(), AC_one=g.dAC_SmoothGrad.mean(), AC_avg=g.dAC_avg_SmoothGrad.mean(), AC_corr=g.dAC_corr_SmoothGrad.mean())))
        res['SmoothGrad_equal_compute'] = sg.mean().round(3).to_dict()
    out[pop] = res
k = list(tests); ps = np.array([tests[x] for x in k]); o = np.argsort(ps); run = 0; holm = {}
for j, i in enumerate(o): run = max(run, min(1, (len(ps) - j) * ps[i])); holm[k[i]] = run
out['holm'] = holm; out['ev_change_mean_compat'] = float(d[d.compat == 1].ev_change.mean()); out['sA_sC'] = [float(d.sA.mean()), float(d.sC.mean())]
json.dump(out, open('results/tables/M_validation.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 3)))
