"""Two-lab reproducibility figure from results/tables/twolab (check_conditions.csv, check_summary.json)
and the raw sweep (mean rank per explainer and budget). Usage: python scripts/make_twolab_figure.py --paper <dir>"""
import argparse, glob, os, re, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); from figstyle import *
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); a = ap.parse_args()
R = os.path.join(os.path.dirname(__file__), "..", "results"); setup(); EXP = ["Saliency", "IG", "SmoothGrad", "GradientSHAP"]
rows = []
for f in glob.glob(os.path.join(R, "selfnoise", "imagenet_*_seed*_*_n*.csv")):
    m, s, e, n = re.match(r".*imagenet_(.+)_seed(\d)_(\w+?)_n(\d+)\.csv", f).groups(); q = pd.read_csv(f)
    if "d_corr" not in pd.read_csv(f.replace(f"_{e}_n{n}", "_SmoothGrad_n4"), nrows=1): continue
    rows.append(dict(model=m, seed=int(s), expl=e, n=int(n), rel=q.raw_rel.mean(), d_corr=(q.d_corr if "d_corr" in q else q.d).mean()))
S = pd.DataFrame(rows)
def ranks(score):
    out = {}
    for nb in (4, 16, 64):
        rk = []
        for (m, s), q in S.groupby(["model", "seed"]):
            v = {e: q[(q.expl == e) & (q.n == (0 if e in ("Saliency", "IG") else nb))][score].iloc[0] for e in EXP}
            o = sorted(EXP, key=lambda e: v[e]); rk.append({e: o.index(e) + 1 for e in EXP})
        out[nb] = pd.DataFrame(rk).mean()
    return pd.DataFrame(out)
sm = json.load(open(os.path.join(R, "tables", "twolab", "check_summary.json")))["n4"]
fig = plt.figure(figsize=(COLW, 2.25)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=1.05)
for k, (score, title) in enumerate([("rel", "a  toolkit score"), ("d_corr", "b  corrected ERI")]):
    ax = fig.add_subplot(gs[0, k]); Rk = ranks(score)
    for e in EXP:
        ax.plot([0, 1, 2], Rk.loc[e].values, marker=EXPL_MARK[e], color=EXPL_COL[e], lw=1.4, ms=3.5, label=lab(e))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["4", "16", "64"]); ax.set_xlabel("samples $n$", fontsize=6.5)
    ax.set_ylim(4.4, 0.6); ax.set_yticks([1, 2, 3, 4]); ax.set_title(title, fontsize=7); ax.grid(axis="x", visible=False)
    if k == 0: ax.set_ylabel("mean rank (1 = most stable)", fontsize=6.5)
ax = fig.add_subplot(gs[0, 2]); labs = [("rel", "toolkit"), ("avg_rel", "2-call rel."), ("d_avg", "2-call dir."), ("d_corr", "ERI corr.")]
y = np.arange(len(labs))[::-1]
for yy, (c, l) in zip(y, labs):
    v = sm[c]; col = SCORE_COL["ERI"] if c == "d_corr" else "#a8a7a1"
    ax.barh(yy, v["tau"], color=col, height=.6, edgecolor="white", lw=1.5); ax.plot(v["ci"], [yy, yy], color=INK, lw=.9)
    ax.text(1.08, yy, f"{100*v['top']:.0f}%", va="center", fontsize=6, color=INK2)
ax.set_yticks(y); ax.set_yticklabels([l for _, l in labs], fontsize=6.3); ax.set_xlim(0, 1.25); ax.set_xticks([0, .5, 1])
ax.set_xlabel("bars: Kendall $\\tau$ (n vs 64)", fontsize=6.5); ax.set_title("c  $\\tau$ and % same top", fontsize=7); ax.grid(axis="y", visible=False)
h, l = fig.axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.45, 1.1), ncol=4, fontsize=6, handlelength=1.5, columnspacing=.8)
fig.savefig(os.path.join(a.paper, "figures", "fig_twolab.pdf")); print("ok")
