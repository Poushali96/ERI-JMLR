"""Test 2 of ANALYSIS_PLAN_snr.md: plug-in kappa prediction of averaged distance on ImageNet selfnoise sweep."""
import glob, re, numpy as np, pandas as pd
rows = []
for f in glob.glob('results/selfnoise/imagenet_*_*_n*.csv'):
    m = re.search(r'imagenet_(.+)_seed(\d)_(\w+)_n(\d+)\.csv', f); h = open(f).readline()
    if 'd_corr' not in h or m.group(3) not in ('SmoothGrad', 'GradientSHAP'): continue
    q = pd.read_csv(f); q = q[q.n_kept > 0]
    rho = (2 / q.sn_rel.clip(lower=1e-6) ** 2 - 1).clip(lower=1e-3)          # per-call SNR plug-in
    k = 1 / (1 + 1 / (2 * rho))                                                # averaging two calls: rho_avg = 2 rho, kappa^2 ~ (1+1/rho_avg)^-2 (same SNR both sides)
    c = (q.cross / np.sqrt((q.den * q.den2).clip(lower=1e-30))).clip(-1, 1)
    pred = np.sqrt((2 - 2 * k * c).clip(lower=0))
    rows.append(dict(model=m.group(1), seed=int(m.group(2)), expl=m.group(3), n=int(m.group(4)), rho_med=rho.median(), kappa_med=k.median(),
                     d_avg_obs=q.d_avg.mean(), d_avg_pred=pred.mean(), d_corr=q.d_corr.mean(), gap=q.d_avg.mean() - q.d_corr.mean(), undef=q.d_corr_undef_frac.mean(), clip=q.d_corr_clip_frac.mean()))
R = pd.DataFrame(rows); R.to_csv('results/tables/snr_imagenet_audit.csv', index=False)
pd.set_option('display.width', 200)
print(R.groupby(['expl', 'n'])[['rho_med', 'kappa_med', 'd_avg_obs', 'd_avg_pred', 'd_corr', 'gap', 'undef', 'clip']].mean().round(3).to_string())
print('abs pred error mean', round((R.d_avg_obs - R.d_avg_pred).abs().mean(), 4), 'corr(rho, gap)', round(np.corrcoef(np.log(R.rho_med), R.gap)[0, 1], 3))
