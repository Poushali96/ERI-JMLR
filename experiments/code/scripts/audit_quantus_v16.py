"""v16 audit of the Quantus replication from cached per-pair outputs (no new runs)."""
import glob, json, sys, numpy as np, pandas as pd
DIR = sys.argv[1] if len(sys.argv) > 1 else 'results/quantus_bench'; TAG = DIR.split('/')[-1]
from scipy.stats import kendalltau
EXP = ['Saliency', 'IG', 'InputXGradient', 'GradientShap', 'SmoothGrad']; STO = ['GradientShap', 'SmoothGrad']
rng = np.random.default_rng(1); B = 1000
def load(f):
    df = pd.read_csv(f); df['pert'] = df.groupby(['expl', 'lab', 'img']).cumcount(); return df
def block(df, e, L): return df[(df.expl == e) & (df.lab == ('det' if e not in STO else L))].set_index(['img', 'pert']).sort_index()
# --- method definitions: per-explainer score from a block z and pair mask m (bool Series on same index)
def per_img(z, col, m, agg):
    v = z.loc[m[m].index, col]; return v.groupby(level=0).agg(agg)
METHODS = {
 'A_native_maxsens(all pairs, max, unnormalised)': ('maxsens_all', None),
 'A_q_maxsens_maxnormalised(all pairs, max)': ('maxsens_q_all', None),
 'A_adm_max_rel(admissible, max)': ('rel', 'max'),
 'B_mean_rel(admissible)': ('rel', 'mean'),
 'C_d_onecall': ('d', 'mean'), 'D_d_onecall_2n': ('d2n', 'mean'), 'E_d_avg_twocall': ('d_avg', 'mean'), 'F_d_corr': ('d_corr', 'mean'),
 'G_Rhat_aggregate': ('Rhat', None)}
def scores(blocks, masks, imgs):
    out = {}
    for name, (col, agg) in METHODS.items():
        v = []
        for e in EXP:
            z = blocks[e]; m = masks[e]
            if col == 'maxsens_all': v.append(z.groupby(level=0).maxsens.first().loc[imgs].mean()); continue
            if col == 'maxsens_q_all': v.append(z.groupby(level=0).maxsens_q.first().loc[imgs].mean()); continue
            if col == 'Rhat':
                zz = z.loc[m[m].index]; zz = zz[zz.index.get_level_values(0).isin(imgs)]
                v.append(np.sqrt(max(zz.num.sum(), 0) / zz.den.sum())); continue
            s = per_img(z, col, m, agg); v.append(s.reindex(imgs).mean())
        out[name] = np.array(v)
    return out
def agree(a, b):
    if np.isnan(a).any() or np.isnan(b).any(): return np.nan, np.nan
    return kendalltau(a, b)[0], int(np.argmin(a) == np.argmin(b))
rows, boot = [], {}
for f in sorted(glob.glob(DIR + '/seed*.csv.gz')):
    df = load(f); s = int(df.seed.iloc[0])
    BA = {e: block(df, e, 'A') for e in EXP}; BB = {e: block(df, e, 'B') for e in EXP}; BR = {e: block(df, e, 'ref') for e in EXP}
    adm = BA['Saliency'].adm
    clipAny = sum((BA[e]['clip'] > 0) | (BB[e]['clip'] > 0) for e in STO) > 0
    undefAny = sum((BA[e].undef > 0) | (BB[e].undef > 0) for e in STO) > 0
    handlings = {
      'canonical': {e: adm for e in EXP},
      'common_valid_no_clip': {e: adm & ~clipAny & ~undefAny for e in EXP},
      'failure_aware_per_explainer': {e: adm & (BA[e]['clip'] == 0) & (BA[e].undef == 0) for e in EXP}}
    for h, mk in handlings.items():
        mkB = mk if h != 'failure_aware_per_explainer' else {e: adm & (BB[e]['clip'] == 0) & (BB[e].undef == 0) for e in EXP}
        imgs = sorted(set.intersection(*[set(mk[e][mk[e]].index.get_level_values(0)) for e in EXP] + [set(mkB[e][mkB[e]].index.get_level_values(0)) for e in EXP]))
        SA, SB = scores(BA, mk, imgs), scores(BB, mkB, imgs)
        SR = scores(BR, {e: adm for e in EXP}, imgs)
        for name in METHODS:
            t, top = agree(SA[name], SB[name]); tr, _ = agree(SA[name], SR[name])
            rows.append(dict(seed=s, handling=h, method=name, tau_AB=t, top_AB=top, tau_ref=tr, images=len(imgs), pairs_used=int(mk['GradientShap'].sum()),
                             pairs_adm=int(adm.sum()), rankA=''.join(map(str, np.argsort(SA[name]))), rankB=''.join(map(str, np.argsort(SB[name])))))
        if h == 'canonical':   # paired image bootstrap for F vs E, conditional on this seed
            bt = []
            for _ in range(B):
                ii = list(rng.choice(imgs, len(imgs)))
                a = scores(BA, mk, ii); b = scores(BB, mk, ii)
                bt.append([agree(a[k], b[k])[0] for k in ['F_d_corr', 'E_d_avg_twocall', 'A_native_maxsens(all pairs, max, unnormalised)']])
            boot[s] = np.array(bt)
R = pd.DataFrame(rows); R.to_csv(f'results/tables/{TAG}_v16_matched.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
summ = R.groupby(['handling', 'method']).agg(tau_AB=('tau_AB', 'mean'), tau_sd=('tau_AB', 'std'), top=('top_AB', 'mean'), tau_ref=('tau_ref', 'mean'), images=('images', 'sum'), pairs=('pairs_used', 'sum'), adm=('pairs_adm', 'sum')).round(3)
print(summ.to_string())
bt = np.mean([boot[s] for s in boot], 0)
for i, j, lab in [(0, 1, 'F-E'), (0, 2, 'F-A_native')]:
    d = bt[:, i] - bt[:, j]; print(lab, 'boot CI', np.nanpercentile(d, [2.5, 97.5]).round(3), 'p', round(min(1, 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0)) + 1 / B), 4))
print(R[R.handling == 'canonical'].pivot(index='seed', columns='method', values='tau_AB').round(2).to_string())

# ---- equal-compute accuracy vs reference (target: mean-map direction, ref = d_corr at n=512), per handling
E = []
for f in sorted(glob.glob(DIR + '/seed*.csv.gz')):
    df = load(f); s_ = int(df.seed.iloc[0])
    for e in STO:
        a, r = block(df, e, 'A'), block(df, e, 'ref'); ok = a.adm & (r['clip'] == 0) & (r.undef == 0)
        for h, mk in [('canonical', a.adm), ('ref_unclipped', ok), ('both_unclipped', ok & (a['clip'] == 0) & (a.undef == 0))]:
            ia = a[mk].groupby(level=0)[['d_corr', 'd_avg', 'd2n', 'd']].mean(); ir = r[mk].groupby(level=0).d_corr.mean()
            for c in ['d_corr', 'd_avg', 'd2n', 'd']:
                E.append(dict(seed=s_, expl=e, handling=h, score=c, err=(ia[c] - ir).abs().mean(), n_img=len(ir), pairs=int(mk.sum())))
        E.append(dict(seed=s_, expl=e, handling='ref_selfnoise', score='sn_ref_512', err=r[r.adm].sn.mean(), n_img=0, pairs=int(r.adm.sum())))
        E.append(dict(seed=s_, expl=e, handling='ref_clip_rate', score='clip_ref', err=r[r.adm]['clip'].mean(), n_img=0, pairs=0))
E = pd.DataFrame(E); E.to_csv(f'results/tables/{TAG}_v16_errors.csv', index=False)
print(E.groupby(['expl', 'handling', 'score']).agg(err=('err', 'mean'), sd=('err', 'std'), imgs=('n_img', 'sum')).round(3).to_string())
# ---- norms and thresholds (only if saved)
f0 = sorted(glob.glob(DIR + '/seed*.csv.gz'))
if 'nA1' in pd.read_csv(f0[0], nrows=2).columns:
    N = pd.concat(pd.read_csv(f, usecols=['seed', 'expl', 'lab', 'nA1', 'den', 'den2', 'adm', 'd_corr', 'd', 'd_avg']) for f in f0)
    q = N.groupby(['expl', 'lab']).nA1.describe(percentiles=[.01, .05, .5, .95])[['min', '1%', '5%', '50%', '95%']]
    q['frac<1e-12'] = N.groupby(['expl', 'lab']).nA1.apply(lambda v: (v < 1e-12).mean()); q['frac<1e-6'] = N.groupby(['expl', 'lab']).nA1.apply(lambda v: (v < 1e-6).mean())
    print(q.to_string())
    N['snr_low'] = N.den <= 0
    print('M<=0 or M2<=0 rate by expl/lab:'); print(N[N.adm].groupby(['expl', 'lab']).apply(lambda g: ((g.den <= 0) | (g.den2 <= 0)).mean()).round(4).to_string())
    for thr in ['1e-12', '1e-8', '1e-6', 'rel1e-3']:
        med = N.groupby(['expl', 'lab']).nA1.transform('median'); t = (1e-3 * med) if thr == 'rel1e-3' else float(thr)
        print('threshold', thr, 'share of admissible pairs flagged near-zero:', round(float((N[N.adm].nA1 < t[N.adm] if thr == 'rel1e-3' else N[N.adm].nA1 < t).mean()), 5))
