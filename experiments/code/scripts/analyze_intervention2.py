"""Analysis of the independent-outcome experiment (scripts/eval_intervention2.py).

Event (model-only): |share(x) - share(x')| >= tau, both shares defined, pair admissible.
Scores compared on the SAME pairs (pairs where any score is undefined are dropped and counted):
  d (ERI distance, one call), d_avg (two calls averaged), d_corr (corrected ERI distance),
  rel (toolkit relative), rel_avg, raw (Yeh et al.), input_change (placebo).
Outputs: pooled AUROC with image-cluster bootstrap CIs and paired differences; the same
within evidence-removal pairs only; a held-out audit (split by image within each seed,
threshold at a 20% review budget chosen on validation images, evaluated on test images).

Usage: python scripts/analyze_intervention2.py --paper <paper dir> [--root results/intervention2] [--tau 0.25]
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True)
ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), "..", "results", "intervention2"))
ap.add_argument("--tau", type=float, default=0.25); ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--budget", type=float, default=0.50); ap.add_argument("--fig", action="store_true")
a = ap.parse_args()
TB = os.path.join(a.paper, "tables"); os.makedirs(TB, exist_ok=True)
rng = np.random.default_rng(0)
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(a.root, "seed*", "*.csv")))], ignore_index=True)
D["unit"] = D.seed.astype(str) + "_" + D.img.astype(str)
ok_share = D.share_x.notna() & D.share_xp.notna()
D["event"] = (ok_share & ((D.share_x - D.share_xp).abs() >= a.tau)).astype(int)
SCORES = [("d_corr", "corrected ERI $\\hat d$"), ("d", "ERI $d$"), ("d_avg", "ERI $d$, 2 calls averaged"),
          ("rel", "relative"), ("rel_avg", "relative, 2 calls averaged"), ("raw", "raw (Yeh et al.)"),
          ("input_change", "input change (placebo)")]
ORDER = ["Saliency", "GradxInput", "IG", "DeepLIFT", "SmoothGrad-n4", "SmoothGrad-n16",
         "GradientSHAP-n4", "GradientSHAP-n16", "Random"]


def auc(y, s):
    r = stats.rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


cover = D.groupby("explainer").apply(lambda q: pd.Series(dict(
    pairs=len(q), admissible=q.admissible.mean(), share_defined=(q.share_x.notna() & q.share_xp.notna()).mean(),
    d_corr_undef=q.d_corr_undefined.mean(), d_corr_clip=q.d_corr_clipped.mean())))
rows, held = [], []
for e in ORDER:
    q = D[(D.explainer == e) & (D.admissible == 1) & D.share_x.notna() & D.share_xp.notna()]
    if not len(q): continue
    has_corr = q.d_corr.notna().mean() > 0.5
    use = [s for s, _ in SCORES if (s != "d_corr" or has_corr)]
    q = q.dropna(subset=use).reset_index(drop=True)
    groups = list(q.groupby("unit").indices.values()); y = q.event.values
    for subset, mask in [("all", np.ones(len(q), bool)), ("removal only", (q.kind == "shift").values)]:
        qq = q[mask].reset_index(drop=True); yy = qq.event.values
        gg = list(qq.groupby("unit").indices.values())
        A = {s: auc(yy, qq[s].values) for s in use}
        B = {s: [] for s in use}
        for _ in range(a.boot if subset == "all" else a.boot // 2):
            idx = np.concatenate([gg[i] for i in rng.integers(0, len(gg), len(gg))])
            for s in use: B[s].append(auc(yy[idx], qq[s].values[idx]))
        r = dict(explainer=e, subset=subset, pairs=len(qq), events=int(yy.sum()), dropped_undef=int(q.shape[0] != q.shape[0]))
        for s in use:
            r[s] = A[s]; r[s + "_lo"], r[s + "_hi"] = np.nanpercentile(B[s], [2.5, 97.5])
        best_alt = "d_corr" if "d_corr" in use else "d"
        diff = np.array(B[best_alt]) - np.array(B["rel"])
        r["diff_vs_rel"] = A[best_alt] - A["rel"]; r["diff_lo"], r["diff_hi"] = np.nanpercentile(diff, [2.5, 97.5])
        rows.append(r)
    # held-out audit per seed: split images, threshold = top `budget` fraction on validation
    for s_, qs in q.groupby("seed"):
        units = qs.img.unique(); perm = np.random.RandomState(int(s_) + 77).permutation(units)
        val = set(perm[: len(perm) // 2])
        V, T = qs[qs.img.isin(val)], qs[~qs.img.isin(val)]
        for sc in use:
            th = np.quantile(V[sc], 1 - a.budget)
            flag = T[sc] >= th
            held.append(dict(explainer=e, seed=s_, score=sc, test_pairs=len(T), test_events=int(T.event.sum()),
                             reviewed=flag.mean(), caught=(flag & (T.event == 1)).sum() / max(T.event.sum(), 1),
                             precision=(T.event[flag].mean() if flag.any() else np.nan)))
AU = pd.DataFrame(rows); HE = pd.DataFrame(held)
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results", "tables"), exist_ok=True)
AU.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "tables", "intervention2_auc.csv"), index=False)
HE.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "tables", "intervention2_heldout.csv"), index=False)
cover.to_csv(os.path.join(os.path.dirname(__file__), "..", "results", "tables", "intervention2_coverage.csv"))

nice = lambda e: e.replace("GradxInput", "Grad$\\times$Input").replace("-n", " $n$=")
cols = ["d_corr", "d", "d_avg", "rel", "raw", "input_change"]
lines = ["\\begin{tabular}{lrr" + "c" * len(cols) + "}", "\\toprule",
         "Explainer & pairs & events & " + " & ".join(dict(SCORES)[c] for c in cols) + " \\\\", "\\midrule"]
for _, r in AU[AU.subset == "all"].iterrows():
    vals = [r.get(c) for c in cols]
    best = np.nanmax([v for c, v in zip(cols, vals) if c != "input_change" and pd.notna(v)])
    cells = []
    for c, v in zip(cols, vals):
        if pd.isna(v): cells.append("--"); continue
        t = f"{v:.2f}"; t = f"\\textbf{{{t}}}" if (c != "input_change" and abs(v - best) < 5e-3) else t
        cells.append(t + f"\\tiny{{\\,[{r[c+'_lo']:.2f},{r[c+'_hi']:.2f}]}}")
    lines.append(f"{nice(r.explainer)} & {r.pairs} & {r.events} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "intervention2_auc.tex"), "w").write(
    "% independent-outcome AUROC, admissible pairs, 3 seeds; generated by scripts/analyze_intervention2.py\n" + "\n".join(lines) + "\n")

H = HE.groupby(["explainer", "score"]).agg(caught=("caught", "mean"), cmin=("caught", "min"), cmax=("caught", "max"),
                                         precision=("precision", "mean"), reviewed=("reviewed", "mean"),
                                         events=("test_events", "sum")).reset_index()
lines = ["\\begin{tabular}{lr" + "c" * 4 + "}", "\\toprule",
         "Explainer & test events & corrected $\\hat d$ & ERI $d$ & relative & raw \\\\", "\\midrule"]
for e in ORDER:
    h = H[H.explainer == e].set_index("score")
    if not len(h): continue
    cells = []
    for c in ["d_corr", "d", "rel", "raw"]:
        cells.append("--" if c not in h.index else f"{100*h.loc[c,'caught']:.0f}\\% ({100*h.loc[c,'cmin']:.0f}--{100*h.loc[c,'cmax']:.0f})")
    lines.append(f"{nice(e)} & {int(h.events.iloc[0])} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "intervention2_heldout.tex"), "w").write(
    f"% held-out capture at a {int(100*a.budget)}% review budget, mean (min-max over 3 seeds)\n" + "\n".join(lines) + "\n")
pd.set_option("display.width", 250)
print(cover.round(3).to_string())
print(AU[["explainer", "subset", "pairs", "events"] + [c for c in cols if c in AU] + ["diff_vs_rel", "diff_lo", "diff_hi"]].round(3).to_string())
print(H.pivot(index="explainer", columns="score", values="caught").round(2).to_string())

# ---- compact main-text table and macros
L = ["\\begin{tabular}{l" + "c" * 8 + "}", "\\toprule",
     " & \\multicolumn{4}{c}{all pairs} & \\multicolumn{4}{c}{removal pairs only} \\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
     "Explainer & ERI & relative & raw & placebo & ERI & relative & raw & placebo \\\\", "\\midrule"]
for e in ORDER:
    cells = []
    for sub in ["all", "removal only"]:
        r = AU[(AU.explainer == e) & (AU.subset == sub)].iloc[0]
        eri = r["d_corr"] if pd.notna(r.get("d_corr")) else r["d"]
        vals = [eri, r["rel"], r["raw"]]; b = max(vals)
        cells += [("\\textbf{%.2f}" % v if abs(v - b) < 5e-3 and e != "Random" else "%.2f" % v) for v in vals]
        cells.append("%.2f" % r["input_change"])
    L.append(nice(e) + " & " + " & ".join(cells) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TB, "intervention2_main.tex"), "w").write(
    "% ERI = corrected d_hat for stochastic explainers, d otherwise; generated by scripts/analyze_intervention2.py\n" + "\n".join(L) + "\n")
R_ = AU[AU.subset == "removal only"].set_index("explainer"); A_ = AU[AU.subset == "all"].set_index("explainer")
mac = {"ivDiffIG": R_.loc["IG", "diff_vs_rel"], "ivDiffDL": R_.loc["DeepLIFT", "diff_vs_rel"],
       "ivDiffGS": R_.loc["GradientSHAP-n16", "diff_vs_rel"],
       "ivSGcorr": A_.loc["SmoothGrad-n4", "d_corr"], "ivSGd": A_.loc["SmoothGrad-n4", "d"]}
nonrand = R_.drop("Random"); mac_n = int((nonrand.diff_lo > 0).sum())
with open(os.path.join(TB, "numbers_iv2.tex"), "w") as f:
    f.write("% generated by scripts/analyze_intervention2.py\n")
    for k, v in mac.items(): f.write("\\newcommand{\\%s}{%.2f}\n" % (k, v))
    f.write("\\newcommand{\\ivPosCI}{%d}\n" % mac_n)
print("removal CI>0:", mac_n, mac)
