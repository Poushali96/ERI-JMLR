"""Analysis per ANALYSIS_PLAN_quantus.md (fixed before outcomes)."""
import glob, json, numpy as np, pandas as pd
from scipy.stats import kendalltau
rng = np.random.default_rng(0); B = 2000
EXP = ['Saliency', 'IG', 'InputXGradient', 'GradientShap', 'SmoothGrad']; STO = ['GradientShap', 'SmoothGrad']
SC = ['maxsens_q', 'maxsens', 'rel', 'd', 'd2n', 'd_avg', 'd_corr']
FIX = [(i, j) for i in range(5) for j in range(i + 1, 5) if EXP[i] not in STO and EXP[j] not in STO]
def img_table(z):
    a = z[z.adm]
    g = a.groupby('img')[['rel', 'd', 'd2n', 'd_avg', 'd_corr', 'num', 'den']].mean()
    g[['maxsens_q', 'maxsens']] = z.groupby('img')[['maxsens_q', 'maxsens']].first()
    return g
def lab(df, L):
    out = {}
    for e in EXP:
        z = df[(df.expl == e) & (df.lab == ('det' if e not in STO else L))]; out[e] = img_table(z)
    return out
def score(T, imgs, c):
    return np.array([T[e].loc[imgs, c].mean() for e in EXP])
def agree(a, b):
    tau = kendalltau(a, b)[0]; rev = [(a[i] - a[j]) * (b[i] - b[j]) < 0 for i in range(5) for j in range(i + 1, 5) if (i, j) not in FIX]
    return tau, int(np.argmin(a) == np.argmin(b)), 1 - np.mean(rev)
res, boots, errs = [], {}, []
for f in sorted(glob.glob('results/quantus_bench_v2/seed*.csv.gz')):
    df = pd.read_csv(f); s = int(df.seed.iloc[0]); A, Bt, R = lab(df, 'A'), lab(df, 'B'), lab(df, 'ref')
    valid = set.intersection(*[set(T[e].dropna(subset=['d_corr']).index) for T in (A, Bt, R) for e in EXP])
    allimg = set(df.img.unique()); imgs = np.array(sorted(valid))
    r = dict(seed=s, images=len(imgs), of=len(allimg))
    for c in SC:
        refc = 'maxsens_q' if c == 'maxsens_q' else ('maxsens' if c == 'maxsens' else ('rel' if c == 'rel' else 'd_corr'))
        a, b, rf = score(A, imgs, c), score(Bt, imgs, c), score(R, imgs, refc)
        r[f'tau_AB_{c}'], r[f'top_AB_{c}'], r[f'conc_AB_{c}'] = agree(a, b); r[f'tau_ref_{c}'], r[f'top_ref_{c}'], _ = agree(a, rf)
        r[f'rank_A_{c}'] = ''.join(map(str, np.argsort(a))); r[f'rank_B_{c}'] = ''.join(map(str, np.argsort(b)))
    bt = {c: [] for c in SC}
    for _ in range(B):
        ii = rng.choice(imgs, len(imgs))
        for c in SC: bt[c].append(agree(score(A, ii, c), score(Bt, ii, c))[0])
    boots[s] = {c: np.array(v) for c, v in bt.items()}; res.append(r)
    for e in STO:   # (D) equal compute, per image, target = d_corr at ref
        ref = R[e].loc[imgs, 'd_corr']
        for c in ['d_corr', 'd2n', 'd_avg', 'd']:
            errs.append(pd.DataFrame(dict(seed=s, expl=e, score=c, img=imgs, err=(A[e].loc[imgs, c] - ref).abs().values)))
    for e in EXP:
        for L, T in (('A', A), ('B', Bt)):
            z = df[(df.expl == e) & (df.lab == ('det' if e not in STO else L))]
            r[f'undef_{e}_{L}'] = z[z.adm].undef.mean(); r[f'clip_{e}_{L}'] = z[z.adm]['clip'].mean()
    r['coverage'] = df[df.expl == 'Saliency'].adm.mean()
Rs = pd.DataFrame(res); Rs.to_csv('results/tables/quantus_bench_v2_conditions.csv', index=False)
summ = {}
for c in SC:
    m = np.mean([boots[s][c] for s in boots], 0)
    summ[c] = dict(tau_AB=Rs[f'tau_AB_{c}'].mean(), ci=np.nanpercentile(m, [2.5, 97.5]).round(3).tolist(), top_AB=Rs[f'top_AB_{c}'].mean(), conc_nonfixed=Rs[f'conc_AB_{c}'].mean(), tau_ref=Rs[f'tau_ref_{c}'].mean(), top_ref=Rs[f'top_ref_{c}'].mean())
pv = {}
for y in ['maxsens', 'd_avg']:
    dd = np.mean([boots[s]['d_corr'] - boots[s][y] for s in boots], 0); est = summ['d_corr']['tau_AB'] - summ[y]['tau_AB']
    pv[f'tauAB_dcorr_minus_{y}'] = dict(diff=est, ci=np.percentile(dd, [2.5, 97.5]).round(3).tolist(), p=min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()) + 1 / B))
E = pd.concat(errs)
for e in STO:
    for y in ['d2n', 'd_avg']:
        diffs = []
        for s, g in E[E.expl == e].groupby('seed'):
            w = g.pivot(index='img', columns='score', values='err'); diffs.append(w)
        W = pd.concat(diffs, keys=range(len(diffs))); dv = (W[y] - W['d_corr']).values
        bb = [rng.choice(dv, len(dv)).mean() for _ in range(B)]
        pv[f'err_{e}_{y}_minus_dcorr'] = dict(diff=dv.mean(), err_dcorr=W['d_corr'].mean(), err_other=W[y].mean(), ci=np.percentile(bb, [2.5, 97.5]).round(3).tolist(), p=min(1, 2 * min((np.array(bb) <= 0).mean(), (np.array(bb) >= 0).mean()) + 1 / B))
ks = list(pv); ps = np.array([pv[k]['p'] for k in ks]); o = np.argsort(ps); run = 0
for k_, i in enumerate(o): run = max(run, min(1, (len(ps) - k_) * ps[i])); pv[ks[i]]['p_holm'] = run
summ['contrasts'] = pv; summ['coverage'] = Rs.coverage.mean(); summ['images'] = int(Rs.images.sum()); summ['of'] = int(Rs['of'].sum())
summ['undef'] = {k: Rs[k].mean() for k in Rs if k.startswith(('undef', 'clip'))}
json.dump(summ, open('results/tables/quantus_bench_v2_summary.json', 'w'), indent=1, default=float)
print(json.dumps(summ, indent=1, default=lambda x: round(float(x), 3)))
print(Rs[[c for c in Rs if c.startswith(('seed', 'images', 'rank_A_maxsens_q', 'rank_B_maxsens_q', 'rank_A_d_corr', 'rank_B_d_corr'))]])
