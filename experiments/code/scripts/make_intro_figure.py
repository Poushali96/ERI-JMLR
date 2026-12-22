"""Figure 1: same input, different explanations (real SmoothGrad maps, ResNet-50, ImageNetV2).
Maps: one image. Bars: mean over --n images (admissible pairs) of the observed one-call distance,
same-input self-noise, the corrected distance from two n=16 calls per input, and a high-sample
one-call distance at n=256 (independent calls; noise shrinks with n but is not zero).
Usage: python scripts/make_intro_figure.py --paper <paper dir> [--n 32]"""
import argparse, os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, os.path.dirname(__file__))
from eribench.imagenet import load_model, load_images
from eribench.explainers import Explainers
from eribench.noisecorr import pair_terms
from eribench import protocol as P
from figstyle import *
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); ap.add_argument("--n", type=int, default=32)
ap.add_argument("--sigma", type=float, default=0.03); a = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); torch.manual_seed(0)
model = load_model("resnet50", dev); X, ids, bg = load_images(a.n, dev, seed=7)
with torch.no_grad(): t = torch.cat([model(X[i:i+8]).argmax(1) for i in range(0, len(X), 8)])
g = torch.Generator().manual_seed(11); Xp = (X + a.sigma * torch.randn(X.shape, generator=g).to(dev))
with torch.no_grad():
    p0 = torch.cat([torch.softmax(model(X[i:i+8]), 1) for i in range(0, len(X), 8)])
    p1 = torch.cat([torch.softmax(model(Xp[i:i+8]), 1) for i in range(0, len(X), 8)])
adm = P.admissible(p0, p1, t)[0].bool().cpu()
E16 = Explainers(model, bg, seed=1, n_samples=16, internal_bs=16); E256 = Explainers(model, bg, seed=2, n_samples=256, internal_bs=16)
rows, maps = [], None
for i in range(len(X)):
    if not adm[i]: continue
    x, xp, ti = X[i:i+1], Xp[i:i+1], t[i:i+1]
    A1, A2, B1, B2 = [E16("SmoothGrad", z, ti).detach() for z in (x, x, xp, xp)]
    R1, R2 = E256("SmoothGrad", x, ti).detach(), E256("SmoothGrad", xp, ti).detach()
    pt = pair_terms(A1, A2, B1, B2)
    rows.append(dict(obs=P.eri_distance(A1, B1).item(), sn=P.eri_distance(A1, A2).item(),
                     corr=pt["d_corr"].item(), ref=P.eri_distance(R1, R2).item(), clipped=pt["d_corr_clipped"].item()))
    if maps is None: maps = dict(x=x[0].cpu(), A1=A1[0].cpu(), A2=A2[0].cpu(), B1=B1[0].cpu(), r=rows[-1])
k = {c: np.array([r[c] for r in rows]) for c in rows[0]}
summ = {c: [float(np.nanmean(v)), float(np.nanstd(v) / np.sqrt(np.isfinite(v).sum()))] for c, v in k.items()}
summ["n_pairs"] = len(rows); summ["n_images"] = a.n
json.dump(summ, open(os.path.join(os.path.dirname(__file__), "..", "results", "tables", "intro_figure.json"), "w"), indent=1)
setup()
mean, std = torch.tensor([0.485, 0.456, 0.406])[:, None, None], torch.tensor([0.229, 0.224, 0.225])[:, None, None]
img = (maps["x"] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() if maps["x"].min() < 0 else maps["x"].permute(1, 2, 0).numpy()
cm = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9cc3ee", "#2a78d6", "#0d3a73"])
def show(axx, m, title):
    h = m.abs().sum(0).numpy(); h = np.clip(h / np.percentile(h, 99), 0, 1)
    axx.imshow(h, cmap=cm, vmin=0, vmax=1); axx.set_title(title, fontsize=7, loc="center", fontweight="normal"); axx.axis("off")
fig = plt.figure(figsize=(COLW, 2.55)); gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05], hspace=.75, wspace=.08)
ax0 = fig.add_subplot(gs[0, 0]); ax0.imshow(img); ax0.axis("off"); ax0.set_title("input $x$", fontsize=7, loc="center", fontweight="normal")
show(fig.add_subplot(gs[0, 1]), maps["A1"], "call 1 on $x$"); show(fig.add_subplot(gs[0, 2]), maps["A2"], "call 2 on $x$")
show(fig.add_subplot(gs[0, 3]), maps["B1"], "call 1 on $x'$")
fig.text(0.02, 0.97, "A  same input, two calls", fontsize=7, fontweight="bold"); fig.text(0.74, 0.97, "B  perturbed", fontsize=7, fontweight="bold")
ax = fig.add_subplot(gs[1, :])
labs = ["observed change\n$d$($x$, $x'$), one call", "self-noise\n$d$(call 1, call 2) on $x$", "corrected $\\hat d$\n(2 calls, $n$=16)", "one call, $n$=256\n(less noise, not zero)"]
vals = [summ["obs"], summ["sn"], summ["corr"], summ["ref"]]; cols = ["#a8a7a1", "#eb6834", SCORE_COL["ERI"], INK2]
for j, ((v, e), c) in enumerate(zip(vals, cols)):
    ax.barh(3 - j, v, color=c, height=.62, edgecolor="white", lw=2); ax.text(v + .02, 3 - j, f"{v:.2f}", va="center", fontsize=6.5)
ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(labs, fontsize=6); ax.set_xlim(0, max(v[0] for v in vals) * 1.25); ax.grid(axis="y", visible=False)
ax.set_xlabel(f"ERI distance, mean over {len(rows)} admissible ImageNet pairs", fontsize=6.5)
fig.text(0.02, 0.52, "C  self-noise is almost as large as the observed change", fontsize=7, fontweight="bold")
fig.text(0.02, 0.485, "D  two calls per input correct the squared-distance terms in expectation", fontsize=7, fontweight="bold", color=SCORE_COL["ERI"])
fig.savefig(os.path.join(a.paper, "figures", "fig_intro.pdf")); print(json.dumps(summ))
