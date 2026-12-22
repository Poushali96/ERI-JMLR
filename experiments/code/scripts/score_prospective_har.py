import json, numpy as np, pandas as pd
from scipy.stats import kendalltau
P = json.load(open('results/prospective_snr/predictions_har.json')); d = pd.read_csv('results/prospective_snr/har_final.csv'); d = d[d.adm]; rng = np.random.default_rng(3); B = 2000; out = {}
det = {e: d[d.expl == e].d.mean() for e in ['Saliency', 'IG']}
for e in ['SmoothGrad', 'ExpGrad']:
    ref = d[(d.expl == e) & (d.n == 512)].set_index('i')
    for n in [4, 32]:
        g = d[(d.expl == e) & (d.n == n)].set_index('i'); r = ref.loc[g.index]; pr = P['explainers'][e]['by_n'][str(n)]
        mom = lambda gg: gg.avg_in.sum() / np.sqrt(gg.avg_na.sum() * gg.avg_nb.sum())
        ea, ec = (g.d_avg - r.d_corr) ** 2, (g.d_corr - r.d_corr) ** 2
        bs = [(lambda k: (mom(g.iloc[k]), (ea.iloc[k] - ec.iloc[k]).mean()))(rng.integers(0, len(g), len(g))) for _ in range(B)]; bs = np.array(bs)
        out[f'{e}_n{n}'] = dict(sim_pred=pr['sim_avg_pred'], sim_pred_ci=pr['sim_avg_ci'], sim_obs=mom(g), sim_obs_ci=np.percentile(bs[:, 0], [2.5, 97.5]).round(4).tolist(),
            P1_within_tol=abs(mom(g) - pr['sim_avg_pred']) <= 0.03, d_avg_pred=pr['d_avg_pred_approx'], d_avg_obs=g.d_avg.mean(), mean_cos_avg_obs=g.cos_avg.mean(),
            d_corr_obs=g.d_corr.mean(), d_ref=r.d_corr.mean(), ref_selfnoise=r.d_self.mean(), mse_avg=ea.mean(), mse_corr=ec.mean(), mse_diff=(ea - ec).mean(), mse_diff_ci=np.percentile(bs[:, 1], [2.5, 97.5]).round(5).tolist(),
            regime_pred=pr['regime'], clip=g['clip'].mean(), undef=g.undef.mean(), M_le0=float((g.den <= 0).mean()), fail_bound=pr['fail_bound'], rho_obs_pooled=g.den.sum() / (0.5 * g.sx.sum()), rho_pred=pr['rho_call'])
for n in [4, 32]:
    obs_avg = {**det, **{e: out[f'{e}_n{n}']['d_avg_obs'] for e in ['SmoothGrad', 'ExpGrad']}}; obs_cor = {**det, **{e: out[f'{e}_n{n}']['d_corr_obs'] for e in ['SmoothGrad', 'ExpGrad']}}
    ref_ = {**det, **{e: out[f'{e}_n{n}']['d_ref'] for e in ['SmoothGrad', 'ExpGrad']}}
    ro_a, ro_c, rr = sorted(obs_avg, key=obs_avg.get), sorted(obs_cor, key=obs_cor.get), sorted(ref_, key=ref_.get)
    out[f'rank_n{n}'] = dict(pred_avg=P[f'rank_avg_n{n}'], obs_avg=ro_a, pred_corr=P[f'rank_corr_n{n}'], obs_corr=ro_c, reference=rr, avg_pred_correct=ro_a == P[f'rank_avg_n{n}'], corr_pred_correct=ro_c == P[f'rank_corr_n{n}'])
json.dump(out, open('results/prospective_snr/scored_har.json', 'w'), indent=1, default=float)
for k, v in out.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
