"""Figures for the realistic-perturbation, replication, low-SNR and review-budget results.
Usage: python scripts/make_result_figures.py --paper <paper dir>"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from figstyle import *
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); a = ap.parse_args()
R = os.path.join(os.path.dirname(__file__), "..", "results", "tables"); FG = os.path.join(a.paper, "figures"); os.makedirs(FG, exist_ok=True)
setup(); STO = ["SmoothGrad", "GradientSHAP"]; MODELS = ["resnet50", "swin_t", "convnext_tiny"]
FAM = ["brightness", "contrast", "blur", "jpeg", "shift"]

# ---- Fig A: natural perturbations
S = pd.read_csv(os.path.join(R, "realistic_summary.csv"))
fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.1))
x = np.arange(len(FAM))
for e in STO:
    s = S[S.explainer == e].set_index("family").loc[FAM]
    ax[0].plot(x, s.ratio, marker=EXPL_MARK[e], color=EXPL_COL[e], label=lab(e))
    off = -0.12 if e == "SmoothGrad" else 0.12
    for i, f in enumerate(FAM):
        ax[1].plot([i + off] * 2, [s.loc[f, "d"], s.loc[f, "dc"]], color=EXPL_COL[e], lw=1.2, alpha=.6)
    ax[1].scatter(x + off, s.d, marker=EXPL_MARK[e], facecolor="white", edgecolor=EXPL_COL[e], s=18, zorder=3, lw=1)
    ax[1].scatter(x + off, s.dc, marker=EXPL_MARK[e], color=EXPL_COL[e], s=18, zorder=3, label=lab(e))
det = S[~S.explainer.isin(STO)].groupby("family").d.mean().loc[FAM]
ax[1].plot(x, det, color=MUTED, ls="--", lw=1, label="deterministic (mean $d$)")
ax[0].axhline(1, color=MUTED, lw=.8, ls=":"); ax[0].set_ylim(0, 1.1)
ax[0].set_ylabel("SN / $\\Delta_S$"); ax[0].set_title("a  Self-noise relative to observed change")
ax[0].text(4.0, 0.05, "deterministic explainers: 0", color=INK2, fontsize=6.5, ha="right")
ax[1].set_ylabel("ERI distance"); ax[1].set_title("b  One-call $d$ (open) vs corrected $\\hat d$ (filled)")
for k in ax: k.set_xticks(x); k.set_xticklabels(FAM)
ax[0].legend(loc="lower left"); ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=6.3)
fig.savefig(os.path.join(FG, "fig_realistic.pdf")); plt.close(fig)

# ---- Fig B: replication forest plot
P = pd.read_csv(os.path.join(R, "replication", "primary_family.csv"))
fig, ax = plt.subplots(figsize=(COLW, 2.9)); y = 0; yt, yl = [], []
for e in STO:
    for m in MODELS:
        for t in ["seed 2, n=16", "n=4, seeds 1+2"]:
            r = P[(P.explainer == e) & (P.model == m) & (P.test == t)].iloc[0]
            ax.plot([r.lo, r.hi], [y, y], color=EXPL_COL[e], lw=1.4)
            ax.scatter(r["diff"], y, marker=EXPL_MARK[e], s=22, zorder=3, color=EXPL_COL[e] if r.sig else "white",
                       edgecolor=EXPL_COL[e], lw=1)
            yt.append(y); yl.append(f"{MODEL_NAME[m]}  {t.split(',')[0] if 'seed 2' in t else 'n=4'}"); y -= 1
    y -= .6
cells = P["diff"].values; pool = cells.mean()
import json; sm = json.load(open(os.path.join(R, "replication", "summary.json")))
lo, hi = sm["pool"][1], sm["pool"][2]
ax.fill([lo, pool, hi, pool], [y, y + .35, y, y - .35], color=INK, zorder=3)
yt.append(y); yl.append("pooled (12 cells)")
ax.axvline(0, color=MUTED, lw=.8); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.3)
ax.set_xlabel("$\\Delta\\rho$: corrected ERI $-$ relative (both two calls)")
ax.grid(axis="y", visible=False)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=EXPL_COL[e], marker=EXPL_MARK[e], lw=1.4, label=lab(e)) for e in STO] + \
    [Line2D([], [], color=INK2, marker="o", ls="", label="filled: Holm $p<0.05$")]
ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=3, fontsize=5.8, handletextpad=.3, columnspacing=.8)
fig.savefig(os.path.join(FG, "fig_replication.pdf")); plt.close(fig)

# ---- Fig C: low-SNR regime
B = pd.read_csv(os.path.join(R, "replication", "snr_bins.csv")); C = pd.read_csv(os.path.join(R, "replication", "coverage.csv"))
fig, ax = plt.subplots(1, 5, figsize=(FULL, 1.9), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.1]))
SCN = [("eri", "corrected $\\hat d$", SCORE_COL["ERI"], "-"), ("d_avg", "2-call avg. direction", INK2, "--"), ("rel_avg", "2-call avg. relative", "#a8a7a1", ":")]
for i, (e, n) in enumerate([(e, n) for e in STO for n in [16, 4]]):
    b = B[(B.explainer == e) & (B.n == n)].sort_values("tercile")
    for c, l, col, ls in SCN:
        ax[i].plot(b.tercile, b[c], color=col, ls=ls, marker="o", ms=3, label=l)
    ax[i].set_title(f"{lab(e)}, $n$={n}", fontsize=7); ax[i].set_xticks([0, 1, 2]); ax[i].set_xticklabels(["low", "mid", "high"])
    ax[i].set_xlabel("self-noise tercile")
    for t, cl in zip(b.tercile, b.clipped): ax[i].text(t, ax[i].get_ylim()[0] if False else -0.07, f"{100*cl:.0f}%", fontsize=5.5, color=MUTED, ha="center")
for k in ax[:4]: k.set_ylim(-0.1, 0.32)
ax[0].set_ylabel("Spearman $\\rho$ with evidence change"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.42, 1.09), ncol=3, fontsize=6.5)
cv = C.groupby(["explainer", "n"]).sum(numeric_only=True).reset_index()
xs = np.arange(4); labs = []
for j, (e, n) in enumerate([(e, n) for e in STO for n in [16, 4]]):
    r = cv[(cv.explainer == e) & (cv.n == n)].iloc[0]
    ax[4].bar(j, r.common_valid / r.admissible * 100, color=EXPL_COL[e], width=.6, alpha=1 if n == 16 else .55, edgecolor="white", lw=2)
    ax[4].text(j, r.common_valid / r.admissible * 100 + 1.5, f"{100*r.common_valid/r.admissible:.0f}", ha="center", fontsize=6)
    labs.append(f"{'SG' if e == 'SmoothGrad' else 'GS'}\n{n}")
ax[4].set_xticks(xs); ax[4].set_xticklabels(labs); ax[4].set_ylim(0, 110); ax[4].set_ylabel("$\\hat d$ defined (% admissible)")
ax[4].set_title("coverage", fontsize=7); ax[4].grid(axis="x", visible=False)
fig.tight_layout(w_pad=.6); fig.savefig(os.path.join(FG, "fig_lowsnr.pdf")); plt.close(fig)

# ---- Fig D: review prioritisation (planted held-out)
H = pd.read_csv(os.path.join(R, "heldout_budgets.csv")); H = H[H.seed == "pooled"]
EX = ["Saliency", "GradxInput", "IG", "DeepLIFT", "SmoothGrad-n4", "SmoothGrad-n16", "GradientSHAP-n4", "GradientSHAP-n16"]
fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.2), sharey=True)
SC2 = [("eri", "ERI", SCORE_COL["ERI"], "o"), ("d_avg", "2-call avg. direction", INK2, "D"), ("rel_avg", "2-call avg. relative", "#a8a7a1", "s"), ("input_change", "placebo (input change)", "#d9d8d3", "x")]
for k, b in enumerate([0.2, 0.5]):
    for j, (c, l, col, mk) in enumerate(SC2):
        q = H[(H.budget == b) & (H.score == c)].set_index("explainer").reindex(EX)
        xx = np.arange(len(EX)) + (j - 1.5) * 0.17
        ax[k].errorbar(xx, 100 * q.recall, yerr=[100 * (q.recall - q.lo), 100 * (q.hi - q.recall)], fmt=mk, color=col, ms=3.5, lw=.9, capsize=0, label=l)
    ax[k].axhline(100 * b, color=MUTED, ls=":", lw=.8); ax[k].set_title(f"{'ab'[k]}  {int(100*b)}% review budget")
    SH = {"Saliency": "Sal.", "GradxInput": "G×I", "IG": "IG", "DeepLIFT": "DL", "SmoothGrad-n4": "SG\n4", "SmoothGrad-n16": "SG\n16", "GradientSHAP-n4": "GS\n4", "GradientSHAP-n16": "GS\n16"}
    ax[k].set_xticks(range(len(EX))); ax[k].set_xticklabels([SH[e] for e in EX], fontsize=6.5)
ax[0].set_ylabel("held-out events caught (%)"); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.5)
fig.savefig(os.path.join(FG, "fig_review.pdf")); plt.close(fig)

# ---- Fig E: per-seed heatmap of the equal-compute contrast
T = pd.read_csv(os.path.join(R, "replication", "cells.csv")); T = T[T.n == 16]
EXX = ["Saliency", "GradxInput", "IG", "SmoothGrad", "GradientSHAP"]
cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f1f0ec", "#2a78d6"])
fig, ax = plt.subplots(1, 2, figsize=(FULL * .78, 1.7))
for k, s in enumerate([1, 2]):
    M = np.array([[T[(T.model == m) & (T.explainer == e) & (T.seed == s)].diff_rel_avg.iloc[0] for e in EXX] for m in MODELS])
    L = np.array([[T[(T.model == m) & (T.explainer == e) & (T.seed == s)].lo_rel_avg.iloc[0] for e in EXX] for m in MODELS])
    Hh = np.array([[T[(T.model == m) & (T.explainer == e) & (T.seed == s)].hi_rel_avg.iloc[0] for e in EXX] for m in MODELS])
    im = ax[k].imshow(M, cmap=cmap, vmin=-.25, vmax=.25, aspect="auto")
    for i in range(3):
        for j in range(5):
            star = "*" if (L[i, j] > 0 or Hh[i, j] < 0) else ""
            ax[k].text(j, i, f"{M[i,j]:+.2f}{star}", ha="center", va="center", fontsize=6.3, color=INK)
    ax[k].set_xticks(range(5)); ax[k].set_xticklabels([lab(e) for e in EXX], fontsize=6.3, rotation=20)
    ax[k].set_yticks(range(3)); ax[k].set_yticklabels([MODEL_NAME[m] for m in MODELS] if k == 0 else [])
    ax[k].set_title(f"{'ab'[k]}  seed {s}"); ax[k].grid(False)
cb = fig.colorbar(im, ax=ax, shrink=.85, pad=.02); cb.set_label("$\\Delta\\rho$ (ERI $-$ 2-call rel.)", fontsize=6.5); cb.ax.tick_params(labelsize=6)
fig.savefig(os.path.join(FG, "fig_seeds.pdf")); plt.close(fig)
print("figures written")
