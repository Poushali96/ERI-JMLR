"""Main-text figures: self-noise sweep, ImageNet (scale, self-noise, sigma), planted AUC.
Run after scripts/make_selfnoise_assets.py (it reads results/tables/selfnoise_sweep.csv
and results/tables/planted_auc.csv).

Usage: python scripts/make_figures.py --paper <paper dir>
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from figstyle import *  # noqa: F401,F403
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); a = ap.parse_args()
R = os.path.join(os.path.dirname(__file__), "..", "results")
FG = os.path.join(a.paper, "figures"); os.makedirs(FG, exist_ok=True)
rd = lambda p: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(R, p)))], ignore_index=True)
setup()


def label_end(ax, x, y, text, color, dy=0, ha="left", **kw):
    ax.annotate(text, (x, y), xytext=(3, dy), textcoords="offset points", va="center", ha=ha,
                fontsize=6.5, color=color, **kw)


# ======================================================================= Figure: n-sweep
SW = pd.read_csv(os.path.join(R, "tables", "selfnoise_sweep.csv"))
order = ["CIFAR-10"] + [m for m in ["resnet50", "densenet121", "convnext_tiny", "swin_t"] if m in set(SW.data)]
fig, axs = plt.subplots(1, len(order), figsize=(FULL, 2.05), sharey=True)
for k, (ax, d) in enumerate(zip(axs, order)):
    q = SW[SW.data == d]
    ns = sorted(q.n[q.n > 0].unique())
    for e in ["IG", "Saliency"]:
        r = q[q.explainer == e]
        if len(r):
            ax.axhline(r["corr"].iloc[0], color=EXPL_COL[e], lw=1.0, ls=(0, (1, 1.5)), zorder=1)
    for e in ["SmoothGrad", "GradientSHAP"]:
        r = q[q.explainer == e].sort_values("n"); c = EXPL_COL[e]
        ax.fill_between(r.n, r.lo, r.hi, color=c, alpha=.16, lw=0, zorder=2)
        ax.plot(r.n, r.raw, ls=(0, (3, 1.6)), lw=1.1, color=c, marker=EXPL_MARK[e], ms=3.6,
                mfc="white", mew=1.0, zorder=3)
        ax.plot(r.n, r["corr"], ls="-", lw=1.7, color=c, marker=EXPL_MARK[e], ms=3.6,
                mec="white", mew=.6, zorder=4)
    ax.set_xscale("log", base=2); ax.set_xticks(ns); ax.set_xticklabels([str(int(v)) for v in ns])
    ax.minorticks_off(); ax.set_xlim(ns[0] / 1.35, ns[-1] * 1.35)
    ax.set_xlabel("samples per call $n$")
    nimg = int(q.images.max())
    ax.set_title(("ImageNet · " if d != "CIFAR-10" else "") + MODEL_NAME[d], loc="left")
    ax.grid(axis="x", visible=False)
    if d == "CIFAR-10":   # annotate the ranking flip
        sg = q[q.explainer == "SmoothGrad"].sort_values("n"); ig = q[q.explainer == "IG"]["corr"].iloc[0]
        ax.annotate("toolkit score of SmoothGrad\ncrosses IG: ranking flips with $n$",
                    xy=(10, ig), xytext=(5, 1.62), fontsize=6.2, color=INK2, ha="left",
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=.6, mutation_scale=6, shrinkA=0, shrinkB=1))
        label_end(ax, ns[0] * 1.0, sg["corr"].iloc[0], "corrected: nearly flat", EXPL_COL["SmoothGrad"], dy=-8, ha="left",
                  fontweight="bold")
axs[0].set_ylabel("relative sensitivity")
axs[0].set_ylim(0.25, 1.95)
h = [Line2D([], [], color=EXPL_COL["SmoothGrad"], marker="o", lw=1.7, ms=3.6, label="SmoothGrad"),
     Line2D([], [], color=EXPL_COL["GradientSHAP"], marker="s", lw=1.7, ms=3.6, label="GradientSHAP"),
     Line2D([], [], color=INK2, lw=1.1, ls=(0, (3, 1.6)), marker="o", mfc="white", ms=3.6, label="toolkit score (one call)"),
     Line2D([], [], color=INK2, lw=1.7, label="noise-corrected (95% CI)"),
     Line2D([], [], color=EXPL_COL["IG"], lw=1.2, ls=(0, (1, 1.5)), label="IG"),
     Line2D([], [], color=EXPL_COL["Saliency"], lw=1.2, ls=(0, (1, 1.5)), label="Saliency  (deterministic)")]
fig.legend(handles=h, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.07), fontsize=6.8, handlelength=2.4,
           columnspacing=1.4)
fig.tight_layout(w_pad=0.8); fig.savefig(os.path.join(FG, "fig_sweep.pdf")); plt.close(fig)
print("fig_sweep done")

# ======================================================================= Figure: ImageNet
I = pd.concat([rd("imagenet/*/*.csv"), rd("imagenet_reduced/*/*.csv")], ignore_index=True)
MODELS = ["resnet50", "densenet121", "convnext_tiny", "swin_t", "vit_b_16"]
REAL = ["Saliency", "GradxInput", "IG", "SmoothGrad", "GradientSHAP"]
agg = I.groupby(["model", "explainer"]).agg(delta=("delta_adm", "mean"), sn=("self_noise", "mean"),
                                            maxs=("max_sens", "mean"), norm=("attr_norm", "mean")).reset_index()
Mt = rd("matched_v3/*/seed*/sigma_*/*.csv")

fig = plt.figure(figsize=(FULL, 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 0.95], wspace=0.42)
# (a) scale
ax = fig.add_subplot(gs[0])
q = agg[agg.explainer.isin(REAL)]
lo, hi = q.norm.min() / 1.5, q.maxs.max() * 1.6
ax.plot([lo, hi], [lo, hi], color=MUTED, lw=.7, ls=(0, (4, 2)), zorder=1)
for e in REAL:
    r = q[q.explainer == e]
    ax.scatter(r.norm, r.maxs, s=20, color=EXPL_COL[e], marker=EXPL_MARK[e], edgecolor="white", lw=.5, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("mean attribution norm $\\|g\\|_2$"); ax.set_ylabel("raw max-sensitivity")
ax.set_title("(a) Raw sensitivity = scale")
ax.legend(handles=[Line2D([], [], ls="none", marker=EXPL_MARK[e], color=EXPL_COL[e], mec="white", mew=.5, ms=4.5,
                          label=lab(e)) for e in REAL], loc="lower right", fontsize=6, handletextpad=.2,
          borderaxespad=.2, labelspacing=.25)
ax.text(0.03, 0.97, "Spearman $\\rho=1.00$\non all 5 models", transform=ax.transAxes, fontsize=6.3, va="top",
        color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=.5))
ax.minorticks_off()
from matplotlib.ticker import FixedLocator, FixedFormatter
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_locator(FixedLocator([2, 5, 10, 20, 50])); axis.set_major_formatter(FixedFormatter(["2", "5", "10", "20", "50"]))
# (b) self-noise decomposition per model
ax = fig.add_subplot(gs[1])
y, ticks, tl = 0, [], []
for m in MODELS:
    for e in ["SmoothGrad", "GradientSHAP"]:
        r = agg[(agg.model == m) & (agg.explainer == e)].iloc[0]; c = EXPL_COL[e]
        ax.barh(y, r.delta, height=.78, color=c, alpha=.28, lw=0)
        ax.barh(y, r.sn, height=.78, color=c, lw=0)
        ax.text(r.delta + .03, y, f"{100*r.sn/r.delta:.0f}%", va="center", fontsize=5.8, color=INK2,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"), zorder=5)
        y += 1
    ticks.append(y - 1.5); tl.append(MODEL_NAME[m]); y += .6
ax.axvline(np.sqrt(2), color=MUTED, lw=.7, ls=(0, (1, 1.5)), zorder=1)
ax.set_ylim(y - .3, -1.7)
ax.text(np.sqrt(2), -1.15, "Random", fontsize=5.8, color=MUTED, ha="center", va="center")
ax.set_yticks(ticks); ax.set_yticklabels(tl); ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 1.72); ax.set_xticks([0, .5, 1, 1.414]); ax.set_xticklabels(["0", "0.5", "1", "$\\sqrt{2}$"])
ax.grid(axis="y", visible=False)
ax.set_xlabel("ERI distance (scale-free, 0–2); label: SN/$\\Delta_S$")
ax.set_title("(b) Same image, two calls: nearly as far")
ax.legend(handles=[Patch(color=EXPL_COL["SmoothGrad"], label="SmoothGrad"),
                   Patch(color=EXPL_COL["GradientSHAP"], label="GradientSHAP"),
                   Patch(color=MUTED, alpha=.28, label="$\\Delta_S$: $x$ vs. $x'$"),
                   Patch(color=MUTED, label="SN: two calls on $x$")],
          loc="lower center", bbox_to_anchor=(0.45, -0.44), ncol=2, fontsize=6.2, handlelength=1.1,
          columnspacing=1.0, handletextpad=.4)
# (c) self-noise share vs sigma (matched study), coverage written under the axis
ax = fig.add_subplot(gs[2])
ad = Mt[Mt.admissible == 1]
pm = ad.groupby(["model", "explainer", "sigma"]).agg(d=("eri_directional", "mean"), sn=("self_noise", "mean")).reset_index()
pm["share"] = 100 * pm.sn / pm.d
cov = Mt.groupby("sigma").admissible.mean()
sig = sorted(cov.index)
for e in ["SmoothGrad", "GradientSHAP"]:
    p = pm[pm.explainer == e].groupby("sigma").share
    c = EXPL_COL[e]
    ax.fill_between(sig, p.min(), p.max(), color=c, alpha=.16, lw=0)
    pool = ad[ad.explainer == e].groupby("sigma").agg(d=("eri_directional", "mean"), sn=("self_noise", "mean"))
    ax.plot(sig, 100 * pool.sn / pool.d, color=c, marker=EXPL_MARK[e], ms=3.6, mec="white", mew=.6)
    label_end(ax, sig[-1], 100 * (pool.sn / pool.d).iloc[-1], lab(e), c, dy=-6 if e == "SmoothGrad" else 6,
              ha="right")
ax.set_ylim(60, 102); ax.set_xticks(sig)
ax.set_xticklabels([f"{s:g}\n{100*cov[s]:.0f}%" for s in sig])
ax.set_xlabel("noise $\\sigma$  /  admissible coverage")
ax.set_ylabel("SN / $\\Delta_S$ (%)")
ax.set_title("(c) Ratio across noise levels")
ax.text(0.02, 0.03, "4 models × 3 seeds;\nband: range over models", transform=ax.transAxes, fontsize=5.8,
        color=MUTED, va="bottom")
ax.grid(axis="x", visible=False)
fig.savefig(os.path.join(FG, "fig_imagenet.pdf")); plt.close(fig)
print("fig_imagenet done")

# ======================================================================= Figure: planted AUC
PL = pd.read_csv(os.path.join(R, "tables", "planted_auc.csv"))
ORDER = ["Saliency", "GradxInput", "IG", "DeepLIFT", "SmoothGrad-n4", "SmoothGrad-n16", "GradientSHAP-n4", "GradientSHAP-n16"]
NAMES = {"GradxInput": "Grad×Input", "SmoothGrad-n4": "SmoothGrad $n$=4", "SmoothGrad-n16": "SmoothGrad $n$=16",
         "GradientSHAP-n4": "GradSHAP $n$=4", "GradientSHAP-n16": "GradSHAP $n$=16"}
SC = [("d", "ERI distance $d$", "o", SCORE_COL["ERI"], -0.22), ("rel", "relative (toolkit)", "s", SCORE_COL["relative"], 0.0),
      ("raw", "raw (Yeh et al.)", "^", SCORE_COL["raw"], 0.22)]
fig, axs = plt.subplots(1, 2, figsize=(COLW, 2.75), sharey=True)
for ax, sg in zip(axs, [0.03, 0.1]):
    ax.axvspan(0, 0.5, color="#f3f2ee", lw=0, zorder=0)
    ax.axvline(0.5, color=MUTED, lw=.7, ls=(0, (3, 2)), zorder=1)
    for i, e in enumerate(ORDER):
        r = PL[(PL.explainer == e) & (PL.sigma == sg)]
        if not len(r) or pd.isna(r.iloc[0]["d"]): continue
        r = r.iloc[0]; few = r.fails < 10
        for s, nm, mk, c, dy in SC:
            if pd.notna(r.get(s + "_lo")):
                ax.plot([r[s + "_lo"], r[s + "_hi"]], [i + dy] * 2, color=c, lw=1.0, alpha=.9, zorder=2,
                        solid_capstyle="round")
            ax.plot(r[s], i + dy, marker=mk, color=c, ms=4.2 if s == "d" else 3.6, mec="white", mew=.5,
                    ls="none", alpha=.35 if few else 1, zorder=3)
        ax.text(1.17, i, f"{int(r.fails)}", fontsize=5.6, color=MUTED, va="center", ha="right")
    ax.set_xlim(0, 1.19); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_title(f"$\\sigma={sg:g}$", loc="center", fontweight="normal")
    ax.grid(axis="y", visible=False); ax.set_xlabel("failure AUC")
    ax.text(0.25, -0.75, "anti-predictive", fontsize=5.6, color=MUTED, ha="center", va="center")
    ax.text(1.17, -0.75, "fails", fontsize=5.6, color=MUTED, ha="right", va="center")
    ax.spines["bottom"].set_bounds(0, 1)
axs[0].set_yticks(range(len(ORDER))); axs[0].set_yticklabels([NAMES.get(e, e) for e in ORDER])
axs[0].set_ylim(len(ORDER) - .5, -1.1); axs[0].tick_params(axis="y", length=0)
fig.legend(handles=[Line2D([], [], color=c, marker=mk, ls="-", lw=1, ms=4, label=nm) for s, nm, mk, c, dy in SC],
           loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.06), fontsize=6.2, handlelength=1.6,
           columnspacing=.8, handletextpad=.4)
fig.tight_layout(w_pad=0.6); fig.savefig(os.path.join(FG, "fig_planted.pdf")); plt.close(fig)
print("fig_planted done")
