"""Planted-feature ground truth: does a stability score predict when an
explanation stops pointing at the evidence?

Test images get a patch (p_match = 0.5) and are kept if the model predicts the
patch class. Correctness of a map = precision@64 of its channel-summed |attr|
(share of its 64 largest pixels inside the 8x8 patch, 64 = patch area).
For each image, noise level sigma in --sigmas and Gaussian draw (same predicted
class), one row with:
  prec_x, prec_xp      correctness at x and x'
  d, raw, rel          ERI distance, raw ||a-a'||, relative ||a-a'||/||a||
  num, den             noise-corrected terms (two calls per input; stochastic only)
A pair "fails" if prec_x >= 0.5 and prec_xp < 0.5.

Usage: python scripts/planted_eval.py --seed 0 [--n 300] [--draws 4] [--sigmas 0.03,0.1]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench.planted import plant
from eribench import protocol as P
from eribench.noisecorr import pair_terms

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--bs", type=int, default=50)
ap.add_argument("--draws", type=int, default=4)
ap.add_argument("--sigmas", default="0.03,0.1")
ap.add_argument("--runs", default=os.path.expanduser("~/eri-runs/planted"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "planted"))
a = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
outdir = os.path.join(a.out, f"seed{a.seed}"); os.makedirs(outdir, exist_ok=True)
d = load_cifar10(dev)
model = load_for_attribution(os.path.join(a.runs, f"seed{a.seed}", "model.pt"), dev)
xt, yt, mt = plant(d["x_test"][:2000], d["y_test"][:2000], seed=7)
with torch.no_grad():
    pred = torch.cat([model(xt[k:k + 500]).argmax(1) for k in range(0, len(yt), 500)])
keep = torch.nonzero(pred == yt).flatten()[:a.n]
X, M = xt[keep], mt[keep]
bg = d["x_train"][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64], device=dev)]
VARIANTS = [("Saliency", 16), ("GradxInput", 16), ("IG", 16), ("DeepLIFT", 16), ("SmoothGrad", 4),
            ("SmoothGrad", 16), ("GradientSHAP", 4), ("GradientSHAP", 16), ("Random", 16)]


def precision(attr, mask, k=64):
    s = attr.abs().sum(1).flatten(1); mk = mask.flatten(1)
    top = s.topk(k, 1).indices
    return mk.gather(1, top).mean(1)


for nm, ns in VARIANTS:
    label = nm if nm not in Explainers.stochastic or nm == "Random" else f"{nm}-n{ns}"
    path = os.path.join(outdir, f"{label}.csv")
    if os.path.exists(path): continue
    t0 = time.time(); rows = []
    E = Explainers(model, bg, seed=a.seed, n_samples=ns)
    stoch = nm in ("SmoothGrad", "GradientSHAP")
    g = torch.Generator().manual_seed(a.seed * 13 + 1)
    for b in range(0, len(X), a.bs):
        x, m = X[b:b + a.bs], M[b:b + a.bs]
        with torch.no_grad(): t = model(x).argmax(1)
        A1 = E(nm, x, t); A2 = E(nm, x, t) if stoch else A1
        px = precision(A1, m).cpu()
        for sig, r in [(float(sg), r) for sg in a.sigmas.split(",") for r in range(a.draws)]:
            xs = (x + sig * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1)
            with torch.no_grad(): same = (model(xs).argmax(1) == t).cpu()
            B1 = E(nm, xs, t); B2 = E(nm, xs, t) if stoch else B1
            pxs = precision(B1, m).cpu()
            dd = P.eri_distance(A1, B1).cpu(); raw = P.raw_distance(A1, B1).cpu()
            rel = raw / A1.flatten(1).norm(dim=1).cpu().clamp_min(1e-12)
            pt = {k: v.cpu() for k, v in pair_terms(A1, A2, B1, B2).items()}
            for i in range(len(x)):
                if not same[i]: continue
                rows.append({"seed": a.seed, "explainer": label, "img": int(keep[b + i]), "sigma": sig, "draw": r,
                             "prec_x": px[i].item(), "prec_xp": pxs[i].item(), "d": dd[i].item(),
                             "raw": raw[i].item(), "rel": rel[i].item(),
                             "num": pt["num"][i].item(), "den": pt["den"][i].item()})
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    print(f"[planted seed{a.seed}] {label} done in {time.time()-t0:.0f}s", flush=True)
print("PLANTED_DONE", a.seed, flush=True)
