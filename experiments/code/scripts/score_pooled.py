import numpy as np, pandas as pd, json
from scipy import stats
from scipy.stats import kendalltau
d = pd.read_csv('results/prospective_snr/har_pooled.csv'); d = d[d.adm]; EXP = ['Saliency', 'IG', 'SmoothGrad', 'ExpGrad']
def est(g):
    cA = g.avg_in.sum() / np.sqrt(g.avg_na.sum() * g.avg_nb.sum()); cC = g.cross.sum() / np.sqrt(g.den.sum() * g.den2.sum())
    return np.sqrt(max(0, 2 - 2 * cA)), np.sqrt(max(0, 2 - 2 * min(cC, 1))), float(cC > 1), g.d_corr.mean(), g['clip'].mean(), g.den.sum() / (0.5 * g.sx.sum()) if g.sx.sum() > 0 else np.inf
rows = []
for (ch, e, n), g in d.groupby(['chunk', 'expl', 'n']):
    DA, DC, ac, Pm, pc, rho = est(g); rows.append(dict(chunk=ch, expl=e, n=n, DA=DA, DC=DC, aggclip=ac, P=Pm, pairclip=pc, rho=rho))
R = pd.DataFrame(rows); out = {}
for e in ['SmoothGrad', 'ExpGrad']:
    ref = R[(R.expl == e) & (R.n == 512)].set_index('chunk').DC
    for n in [4, 32]:
        g = R[(R.expl == e) & (R.n == n)].set_index('chunk'); eA, eC = (g.DA - ref) ** 2, (g.DC - ref) ** 2; x = eA - eC
        k = 1 / (1 + 1 / (2 * g.rho.median()))
        out[f'{e}_n{n}'] = dict(kappa_hat=k, DA=g.DA.mean(), DC=g.DC.mean(), ref=ref.mean(), mseA=eA.mean(), mseC=eC.mean(), diff=x.mean(), ci=stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x)), p=stats.ttest_1samp(x, 0).pvalue, wins=int((x > 0).sum()), aggclip=g.aggclip.mean(), pairclip=g.pairclip.mean())
ps = {k: v['p'] for k, v in out.items()}; o = sorted(ps, key=ps.get); run = 0
for j, kk in enumerate(o): run = max(run, min(1, (len(o) - j) * ps[kk])); out[kk]['p_holm'] = run
for sc in ['DA', 'DC', 'P']:
    t, tr = [], []
    for ch, g in R.groupby('chunk'):
        get = lambda nn: [g[(g.expl == e) & (g.n == (0 if e in ('Saliency', 'IG') else nn))][sc].values[0] for e in EXP]
        refv = [g[(g.expl == e) & (g.n == (0 if e in ('Saliency', 'IG') else 512))]['DC'].values[0] for e in EXP]
        t.append(kendalltau(get(4), get(32))[0]); tr.append(kendalltau(get(4), refv)[0])
    out[f'tau_{sc}'] = dict(n4_vs_n32=np.mean(t), n4_vs_ref=np.mean(tr))
json.dump(out, open('results/prospective_snr/pooled_scored.json', 'w'), indent=1, default=float)
for k, v in out.items(): print(k, {a: (np.round(b, 5) if not isinstance(b, (int, tuple)) else (np.round(b, 5) if isinstance(b, tuple) else b)) for a, b in v.items()})
