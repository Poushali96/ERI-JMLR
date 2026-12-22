"""Replication and low-sample analysis, following ANALYSIS_PLAN_power.md.
Usage: python scripts/analyze_replication.py --paper <paper dir> [--boot 2000]"""
import argparse, glob, os, json
import numpy as np, pandas as pd
from scipy import stats
ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args(); R = os.path.join(os.path.dirname(__file__), "..", "results"); TB = os.path.join(a.paper, "tables")
OUT = os.path.join(R, "tables", "replication"); os.makedirs(OUT, exist_ok=True)
STOCH = ("SmoothGrad", "GradientSHAP"); MODELS = ["resnet50", "swin_t", "convnext_tiny"]
MOD = {"resnet50": "ResNet-50", "swin_t": "Swin-T", "convnext_tiny": "ConvNeXt-T"}
EXPL = ["Saliency", "GradxInput", "IG", "SmoothGrad", "GradientSHAP"]
KEY = ["model", "seed", "image_id", "kind", "alpha"]

def load(d, n):
    fs = glob.glob(os.path.join(R, d, "*", "seed*", "*.csv"))
    return pd.concat([pd.read_csv(f).assign(nsamp=n) for f in fs], ignore_index=True) if fs else pd.DataFrame()
orig, eqc, n4 = load("evidence_imagenet", 16), load("evidence_imagenet_eqc", 16), load("evidence_imagenet_n4", 4)
# reproducibility of the backfill: overlapping columns vs the original files
chk = orig.merge(eqc, on=KEY + ["explainer"], suffixes=("", "_e"))
repro = {c: float(np.nanmax(np.abs(chk[c] - chk[c + "_e"]))) for c in ["tv", "d", "d_corr", "rel", "raw", "sn_d"]}
repro["pairs_compared"] = len(chk)
full = pd.concat([eqc, orig[orig.columns.intersection(eqc.columns)][orig.d_avg.notna()] if "d_avg" in orig else orig.iloc[:0]], ignore_index=True)
full = full.drop_duplicates(KEY + ["explainer", "nsamp"])
D = pd.concat([full, n4], ignore_index=True)
D["eri"] = np.where(D.explainer.isin(STOCH), D.d_corr, D.d)
pairs_same = n4.merge(full[full.explainer.isin(STOCH)], on=KEY + ["explainer"], suffixes=("", "_16"))
repro["n4_vs_n16_tv_maxdiff"] = float((pairs_same.tv - pairs_same.tv_16).abs().max())
SC = ["eri", "d", "d_avg", "rel", "rel_avg", "raw", "input_change"]
rng = np.random.default_rng(0)

def rho_cols(M):            # Spearman of each column of M with last column, vectorised
    r = np.apply_along_axis(stats.rankdata, 0, M); r = r - r.mean(0); r /= np.sqrt((r ** 2).sum(0))
    return (r[:, :-1] * r[:, -1:]).sum(0)

# Joint image bootstrap: for every (model, seed) the same resampled image list is used by every
# cell (explainer, n), so the dependence between cells that share images is kept in pooled intervals.
DRAWS = {}
for (m, s), q in D.groupby(["model", "seed"]):
    ims = np.sort(q.image_id.unique()); DRAWS[(m, s)] = [ims[rng.integers(0, len(ims), len(ims))] for _ in range(a.boot)]

def cell(q, B, key):
    q = q.reset_index(drop=True); M = q[SC + ["tv"]].values
    g = q.groupby("image_id").indices; base = rho_cols(M); E = np.array([], int)
    boot = np.array([rho_cols(M[np.concatenate([g.get(i, E) for i in DRAWS[key][b]])]) for b in range(B)])
    return base, boot

rows, coverage, boots = [], [], {}
for (m, s, e, n), q in D.groupby(["model", "seed", "explainer", "nsamp"]):
    cand = len(q); adm = q[q.admissible == 1]
    valid = adm.dropna(subset=SC + ["tv"])
    coverage.append(dict(model=m, seed=s, explainer=e, n=n, candidate=cand, admissible=len(adm),
                         eri_defined=int(adm.eri.notna().sum()), clipped=int(adm.d_corr_clipped.sum()),
                         undefined=int(adm.d_corr_undefined.sum()), num_neg=int((adm.num < 0).sum()),
                         den_nonpos=int(((adm.den <= 0) | (adm.den2 <= 0)).sum()), common_valid=len(valid),
                         coverage=len(valid) / cand))
    base, bt = cell(valid, a.boot, (m, s)); boots[(m, s, e, n)] = bt
    r = dict(model=m, seed=s, explainer=e, n=n, pairs=len(valid), images=valid.image_id.nunique(),
             evals=4 * n * cand if e in STOCH else 4 * cand)
    r.update({f"rho_{c}": v for c, v in zip(SC, base)})
    for ref in ["rel_avg", "d_avg", "rel"]:
        dd = bt[:, 0] - bt[:, SC.index(ref)]; r[f"diff_{ref}"] = base[0] - base[SC.index(ref)]
        r[f"lo_{ref}"], r[f"hi_{ref}"] = np.percentile(dd, [2.5, 97.5])
        r[f"p_{ref}"] = min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()) + 1 / a.boot)
    # AUROC, event = TV above per-cell median of admissible pairs (score-independent rule)
    y = (valid.tv > valid.tv.median()).values
    for c in ["eri", "d_avg", "rel_avg", "rel", "raw"]:
        rk = stats.rankdata(valid[c]); n1 = y.sum(); n0 = len(y) - n1
        r[f"auc_{c}"] = (rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    rows.append(r)
T = pd.DataFrame(rows); C = pd.DataFrame(coverage)

# ---- primary family: stochastic x model x {seed2 n16, n4 pooled seeds 1-2}; ERI vs rel_avg
def pooled_seeds(m, e, n, seeds):
    qs = [D[(D.model == m) & (D.explainer == e) & (D.nsamp == n) & (D.seed == s) & (D.admissible == 1)].dropna(subset=SC + ["tv"]) for s in seeds]
    # stratified: resample images within each seed, average the per-seed rho difference
    base = np.mean([rho_cols(q[SC + ["tv"]].values) for q in qs], 0)
    bt = np.mean([boots[(m, s, e, n)] for s in seeds], 0)
    return base, bt
prim = []
for e in STOCH:
    for m in MODELS:
        for lab, (n, seeds) in [("seed 2, n=16", (16, [2])), ("n=4, seeds 1+2", (4, [1, 2]))]:
            base, bt = pooled_seeds(m, e, n, seeds); i = SC.index("rel_avg")
            dd = bt[:, 0] - bt[:, i]
            prim.append(dict(explainer=e, model=m, test=lab, diff=base[0] - base[i], lo=np.percentile(dd, 2.5),
                             hi=np.percentile(dd, 97.5), p=min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean()) + 1 / a.boot), _bt=dd))
P = pd.DataFrame(prim); o = np.argsort(P.p.values); k = len(P); adj = np.empty(k); run = 0
for rank, idx in enumerate(o):
    run = max(run, min(1, (k - rank) * P.p.values[idx])); adj[idx] = run
P["p_holm"] = adj; P["sig"] = P.p_holm < 0.05
pool = np.mean(np.stack(P._bt.values), 0); pool_base = P["diff"].mean()
pool_lo, pool_hi = np.percentile(pool, [2.5, 97.5])
pos = int((P.sig & (P["diff"] > 0)).sum()); neg = int((P.sig & (P["diff"] < 0)).sum())
verdict = "supported" if pos >= 1 and pool_lo > 0 and neg == 0 else ("contradicted" if pool_hi < 0 or neg > 0 else "inconclusive")
P.drop(columns="_bt").to_csv(os.path.join(OUT, "primary_family.csv"), index=False)
T.to_csv(os.path.join(OUT, "cells.csv"), index=False); C.to_csv(os.path.join(OUT, "coverage.csv"), index=False)

# ---- retained vs excluded (admissible but not common-valid), stochastic explainers
ex = []
for (m, e, n), q in D[D.explainer.isin(STOCH)].groupby(["model", "explainer", "nsamp"]):
    adm = q[q.admissible == 1]; keep = adm.dropna(subset=SC + ["tv"]); drop = adm.drop(keep.index)
    allp = q
    ex.append(dict(model=m, explainer=e, n=n, nonadm=int((q.admissible == 0).sum()), adm_dropped=len(drop),
                   tv_kept=keep.tv.mean(), tv_dropped=drop.tv.mean() if len(drop) else np.nan,
                   tv_nonadm=q[q.admissible == 0].tv.mean(), inch_kept=keep.input_change.mean(),
                   inch_nonadm=q[q.admissible == 0].input_change.mean(), sn_kept=keep.sn_d.mean(),
                   sn_dropped=drop.sn_d.mean() if len(drop) else np.nan))
EX = pd.DataFrame(ex); EX.to_csv(os.path.join(OUT, "selection.csv"), index=False)

# ---- low SNR: estimation (n=4 vs n=16 two-call average on the same pair) and utility by SNR tercile
sm = pairs_same[(pairs_same.admissible == 1)].copy()
est = []
for (e, m), q in sm.groupby(["explainer", "model"]):
    ref = q.d_avg_16
    for c in ["d", "d_avg", "d_corr"]:
        err = q[c] - ref
        est.append(dict(explainer=e, model=m, est=c, bias=err.mean(), rmse=np.sqrt((err ** 2).mean()),
                        defined=q[c].notna().mean(), clipped=q.d_corr_clipped.mean()))
EST = pd.DataFrame(est); EST.to_csv(os.path.join(OUT, "estimation_n4.csv"), index=False)
snr = []
for (e, n), q in D[(D.explainer.isin(STOCH)) & (D.admissible == 1)].dropna(subset=SC + ["tv"]).groupby(["explainer", "nsamp"]):
    q = q.copy(); q["snr"] = q.sn_d / q.d.clip(lower=1e-9)
    q["bin"] = q.groupby("model").snr.transform(lambda s: pd.qcut(s, 3, labels=False))
    for b, qq in q.groupby("bin"):
        rr = {c: np.mean([stats.spearmanr(z[c], z.tv)[0] for _, z in qq.groupby(["model", "seed"])]) for c in ["eri", "d_avg", "rel_avg"]}
        snr.append(dict(explainer=e, n=n, tercile=int(b), sn_ratio=qq.snr.mean(), clipped=qq.d_corr_clipped.mean(), **rr))
SNR = pd.DataFrame(snr); SNR.to_csv(os.path.join(OUT, "snr_bins.csv"), index=False)

# ---- tables
AST = '$\\ast$'
nice = lambda e: e.replace("GradxInput", "Grad$\\times$Input")
f2 = lambda v: f"{v:+.2f}"
L = ["\\begin{tabular}{llcccc}", "\\toprule", "Explainer & Model & test & $\\Delta\\rho$ [95\\% CI] & $p_{\\text{Holm}}$ & \\\\", "\\midrule"]
for _, r in P.iterrows():
    L.append(f"{r.explainer} & {MOD[r.model]} & {r.test} & {f2(r['diff'])} [{f2(r.lo)},{f2(r.hi)}] & {r.p_holm:.4f} & {AST if r.sig else ''} \\\\")
L += ["\\midrule", f"\\multicolumn{{3}}{{l}}{{pooled (mean of 12)}} & {f2(pool_base)} [{f2(pool_lo)},{f2(pool_hi)}] & & \\\\", "\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "rep_primary.tex"), "w").write("% primary family: corrected ERI vs two-call-averaged relative (equal compute); generated by scripts/analyze_replication.py\n" + "\n".join(L) + "\n")
L = ["\\begin{tabular}{llcccccc}", "\\toprule", " & & \\multicolumn{3}{c}{seed 1} & \\multicolumn{3}{c}{seed 2} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}", "Model & Explainer & ERI & rel.\\ (2-call) & $\\Delta$ [95\\% CI] & ERI & rel.\\ (2-call) & $\\Delta$ [95\\% CI] \\\\", "\\midrule"]
for m in MODELS:
    for i, e in enumerate(EXPL):
        c = []
        for s in [1, 2]:
            r = T[(T.model == m) & (T.explainer == e) & (T.seed == s) & (T.n == 16)].iloc[0]
            c.append(f"{r.rho_eri:.2f} & {r.rho_rel_avg:.2f} & {f2(r.diff_rel_avg)} [{f2(r.lo_rel_avg)},{f2(r.hi_rel_avg)}]")
        L.append(f"{MOD[m] if i == 0 else ''} & {nice(e)} & " + " & ".join(c) + " \\\\")
    if m != MODELS[-1]: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "rep_seeds.tex"), "w").write("% n=16, equal compute; generated by scripts/analyze_replication.py\n" + "\n".join(L) + "\n")
L = ["\\begin{tabular}{llcccccccc}", "\\toprule", "Explainer & $n$ & candidate & admissible & clipped & $N{<}0$ & den$\\le0$ & common & coverage & $\\Delta\\rho$ vs 2-call $d$ \\\\", "\\midrule"]
for e in STOCH:
    for n in [16, 4]:
        c = C[(C.explainer == e) & (C.n == n)].sum(numeric_only=True); t = T[(T.explainer == e) & (T.n == n)]
        L.append(f"{e} & {n} & {int(c.candidate)} & {int(c.admissible)} & {100*c.clipped/c.admissible:.0f}\\% & {int(c.num_neg)} & {int(c.den_nonpos)} & {int(c.common_valid)} & {100*c.common_valid/c.candidate:.0f}\\% & {f2(t.diff_d_avg.mean())} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "rep_coverage.tex"), "w").write("% coverage and failures, pooled over models and seeds; generated by scripts/analyze_replication.py\n" + "\n".join(L) + "\n")
L = ["\\begin{tabular}{llccc}", "\\toprule", "Explainer & estimator & bias & RMSE & defined \\\\", "\\midrule"]
for (e, c), q in EST.groupby(["explainer", "est"], sort=False):
    nm = {"d": "one-call $d$", "d_avg": "two-call averaged", "d_corr": "corrected $\\hat d$"}[c]
    L.append(f"{e} & {nm} & {f2(q.bias.mean())} & {q.rmse.mean():.2f} & {100*q.defined.mean():.0f}\\% \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "rep_estimation.tex"), "w").write("% n=4 estimators vs n=16 two-call average on the same pairs; generated by scripts/analyze_replication.py\n" + "\n".join(L) + "\n")
# seed-1 vs seed-2 replication of 3/15 pattern (one-call rel, the original comparison)
s1 = T[(T.seed == 1) & (T.n == 16)]; s2 = T[(T.seed == 2) & (T.n == 16)]
summ = dict(repro=repro, verdict=verdict, pos=pos, neg=neg, pool=[pool_base, pool_lo, pool_hi],
            s1_pos_rel=int((s1.lo_rel > 0).sum()), s1_neg_rel=int((s1.hi_rel < 0).sum()),
            s2_pos_rel=int((s2.lo_rel > 0).sum()), s2_neg_rel=int((s2.hi_rel < 0).sum()),
            s1_pos_relavg=int((s1.lo_rel_avg > 0).sum()), s2_pos_relavg=int((s2.lo_rel_avg > 0).sum()),
            s1_neg_relavg=int((s1.hi_rel_avg < 0).sum()), s2_neg_relavg=int((s2.hi_rel_avg < 0).sum()),
            det_diff_mean=float(T[~T.explainer.isin(STOCH)].diff_rel_avg.mean()),
            n4_vs_davg=float(T[(T.n == 4)].diff_d_avg.mean()), n16_vs_davg=float(T[(T.n == 16) & T.explainer.isin(STOCH)].diff_d_avg.mean()))
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
with open(os.path.join(TB, "numbers_rep.tex"), "w") as f:
    f.write("% generated by scripts/analyze_replication.py\n")
    for k, v in {"repPos": pos, "repNeg": neg, "repSOnePos": summ["s1_pos_relavg"], "repSTwoPos": summ["s2_pos_relavg"],
                 "repSOneNeg": summ["s1_neg_relavg"], "repSTwoNeg": summ["s2_neg_relavg"]}.items():
        f.write("\\newcommand{\\%s}{%d}\n" % (k, v))
    for k, v in {"repPool": pool_base, "repPoolLo": pool_lo, "repPoolHi": pool_hi, "repDet": summ["det_diff_mean"]}.items():
        f.write("\\newcommand{\\%s}{%.2f}\n" % (k, v))
    g = P[(P.explainer == "GradientSHAP") & (P.model == "convnext_tiny")].set_index("test")
    for k, t in [("repGSCN", "seed 2, n=16"), ("repGSCNfour", "n=4, seeds 1+2")]:
        for sfx, col in [("", "diff"), ("Lo", "lo"), ("Hi", "hi")]:
            f.write("\\newcommand{\\%s%s}{%.2f}\n" % (k, sfx, g.loc[t, col]))
    rawmax = T[T.model.isin(["convnext_tiny", "swin_t"])].rho_raw.max()
    f.write("\\newcommand{\\repRawMax}{%.2f}\n" % rawmax)
    gs4 = C[(C.explainer == "GradientSHAP") & (C.n == 4)].sum(numeric_only=True)
    f.write("\\newcommand{\\repGSfourCov}{%.0f}\n" % (100 * gs4.common_valid / gs4.admissible))
pd.set_option("display.width", 250)
print(json.dumps(summ, indent=1, default=float)); print(P.drop(columns="_bt").round(3).to_string())
print(T[["model", "seed", "explainer", "n", "pairs", "rho_eri", "rho_d_avg", "rho_rel_avg", "rho_rel", "rho_raw", "diff_rel_avg", "lo_rel_avg", "hi_rel_avg", "diff_d_avg"]].round(3).to_string())
print(C.groupby(["explainer", "n"]).sum(numeric_only=True)[["candidate", "admissible", "clipped", "undefined", "num_neg", "den_nonpos", "common_valid"]].to_string())
print(EST.groupby(["explainer", "est"]).mean(numeric_only=True).round(3).to_string()); print(SNR.round(3).to_string()); print(EX.round(3).to_string())
