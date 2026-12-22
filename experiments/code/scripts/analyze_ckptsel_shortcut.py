import numpy as np, pandas as pd, json
from scipy import stats
d = pd.read_csv('results/ckptsel_shortcut/checkpoints.csv'); out = {}
def pick(g, rule):
    e = g[g.eligible == True]
    gate = e[e.val_reliance <= 0.5]; gate = gate if len(gate) else e[e.val_reliance == e.val_reliance.min()]
    sgc = lambda x: np.where(x.val_fail_SG < 0.05, x.val_dcorr_SG, x.val_davg_SG)
    R = {'acc_only': e.loc[e.val_acc.idxmax()], 'earliest': e.loc[e.epoch.idxmin()], 'maxsens': e.loc[e.val_maxsens_IG.idxmin()], 'rel': e.loc[e.val_rel_IG.idxmin()],
         'eri_IG': e.loc[e.val_d_IG.idxmin()], 'davg_SG': e.loc[e.val_davg_SG.idxmin()], 'dcorr_SG': e.loc[e.val_dcorr_SG.idxmin()], 'dcorr_SG_gated': e.iloc[int(np.argmin(sgc(e)))],
         'evid_only': gate.loc[gate.val_acc.idxmax()], 'evid_eri_IG': gate.loc[gate.val_d_IG.idxmin()], 'evid_dcorr_gated': gate.iloc[int(np.argmin(sgc(gate)))],
         'evid_maxsens': gate.loc[gate.val_maxsens_IG.idxmin()], 'evid_davg': gate.loc[gate.val_davg_SG.idxmin()], 'oracle': g.loc[g.shift_acc.idxmax()]}
    return R[rule]
RULES = ['acc_only', 'earliest', 'maxsens', 'rel', 'eri_IG', 'davg_SG', 'dcorr_SG', 'dcorr_SG_gated', 'evid_only', 'evid_eri_IG', 'evid_dcorr_gated', 'evid_maxsens', 'evid_davg', 'oracle']
OUTC = ['epoch', 'val_acc', 'clean_acc', 'shift_acc', 'worst_group', 'nll', 'ece', 'test_reliance', 'test_d_IG']
for env, G in d.groupby('env'):
    S = pd.DataFrame([dict(seed=s, rule=r, **{c: pick(g, r)[c] for c in OUTC}) for s, g in G.groupby('seed') for r in RULES])
    out[env] = S.groupby('rule')[OUTC].mean().loc[RULES].round(4)
    def paired(a, b):
        x = S[S.rule == a].set_index('seed').shift_acc - S[S.rule == b].set_index('seed').shift_acc
        t = stats.ttest_1samp(x, 0) if x.std() > 0 else None
        return dict(mean=x.mean(), sd=x.std(), ci=(stats.t.interval(.95, len(x) - 1, x.mean(), stats.sem(x)) if x.std() > 0 else (x.mean(), x.mean())), p=(t.pvalue if t else 1.0), wins=int((x > 0).sum()), ties=int((x == 0).sum()))
    C = {'a_evidERI_vs_evidOnly': paired('evid_eri_IG', 'evid_only'), 'b_evidERI_vs_evidMaxsens': paired('evid_eri_IG', 'evid_maxsens'), 'c_evidDcorr_vs_evidDavg': paired('evid_dcorr_gated', 'evid_davg'),
         'sec_evidOnly_vs_acc': paired('evid_only', 'acc_only'), 'sec_eri_vs_acc': paired('eri_IG', 'acc_only'), 'sec_maxsens_vs_acc': paired('maxsens', 'acc_only')}
    ps = [C[k]['p'] for k in list(C)[:3]]; o = np.argsort(ps); run = 0
    for j, i in enumerate(o): run = max(run, min(1, (3 - j) * ps[i])); C[list(C)[i]]['p_holm'] = run
    out[env + '_contrasts'] = C; out[env + '_n_eligible'] = G[G.eligible == True].groupby('seed').size().tolist(); out[env + '_shift_range'] = [G.groupby('seed').shift_acc.min().mean(), G.groupby('seed').shift_acc.max().mean()]
    out[env + '_picks'] = S.pivot(index='seed', columns='rule', values='epoch')[RULES].astype(int).to_dict('list')
pd.set_option('display.width', 220)
for env in ['shortcut', 'no_shortcut']:
    print('=====', env, 'eligible per seed', out[env + '_n_eligible'], 'shift acc range over all ckpts', np.round(out[env + '_shift_range'], 3)); print(out[env].to_string())
    for k, v in out[env + '_contrasts'].items(): print(k, {a: (np.round(b, 4) if not isinstance(b, (int, tuple)) else (np.round(b, 4) if isinstance(b, tuple) else b)) for a, b in v.items()})
json.dump({k: (v.to_dict() if isinstance(v, pd.DataFrame) else v) for k, v in out.items()}, open('results/tables/ckptsel_shortcut.json', 'w'), indent=1, default=float)
