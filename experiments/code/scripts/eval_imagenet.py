"""ImageNet-scale stability study on pretrained models (ImageNetV2).

For every image and Gaussian perturbation draw (pixel sigma), one call at x and
one at x' (as toolkits do), plus a second call at x for self-noise. Per image,
over draws: ERI Delta (admissible pairs) and all-pairs Delta; raw AvgSens /
MaxSens (Yeh et al.); relative AvgSens / MaxSens ||a-a'||/||a|| (the Captum and
Quantus defaults); RIS and ROS (Agarwal et al.) at guards tau in {1e-8,1e-4,1e-2},
max over same-class draws; attribution norm; self-noise. Top-1 correctness of
the clean prediction is stored for reference.

Usage: python scripts/eval_imagenet.py --model resnet50 [--n 200] [--draws 6]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.imagenet import load_model, load_images, labels
from eribench.explainers import Explainers
from eribench import protocol as P

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--bs", type=int, default=10)
ap.add_argument("--draws", type=int, default=6)
ap.add_argument("--sigma", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--explainers", default="Saliency,GradxInput,IG,SmoothGrad,GradientSHAP,Random,Constant")
ap.add_argument("--n-samples", type=int, default=16)
ap.add_argument("--ig-steps", type=int, default=16)
ap.add_argument("--internal-bs", type=int, default=64)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "imagenet"))
a = ap.parse_args()
TAUS, EPS = [1e-8, 1e-4, 1e-2], 1e-4

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
model = load_model(a.model, dev)
X, ids, bg = load_images(a.n, dev, seed=a.seed)
y = labels(ids)
outdir = os.path.join(a.out, a.model); os.makedirs(outdir, exist_ok=True)


def guard(v, tau):
    s = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
    return torch.where(v.abs() < tau, tau * s, v)


def rel(u, v, tau):
    u, v = u.flatten(1), v.flatten(1)
    return ((u - v) / guard(u, tau)).norm(dim=1)


for nm in a.explainers.split(","):
    path = os.path.join(outdir, f"{nm}.csv")
    if os.path.exists(path): continue
    t0 = time.time(); rows = []
    E = Explainers(model, bg, seed=a.seed, n_samples=a.n_samples, ig_steps=a.ig_steps, internal_bs=a.internal_bs)
    g = torch.Generator().manual_seed(a.seed * 31 + 5)
    for b in range(0, len(X), a.bs):
        x = X[b:b + a.bs]; B = len(x)
        with torch.no_grad(): z0 = model(x)
        p0 = torch.softmax(z0, 1); t = p0.argmax(1)
        e0 = E(nm, x, t)
        sn = P.eri_distance(e0, E(nm, x, t)).cpu() if nm in E.stochastic else torch.zeros(B)
        acc = {k: torch.zeros(B) for k in ["d_adm", "n_adm", "d_all", "raw_sum", "raw_max", "rel_sum", "rel_max", "n_same"]
               + [f"{m}_{tau:g}" for m in ["RIS", "ROS"] for tau in TAUS]}
        for _ in range(a.draws):
            xs = (x + a.sigma * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1)
            with torch.no_grad(): z1 = model(xs)
            p1 = torch.softmax(z1, 1); es = E(nm, xs, t)
            adm, _, _ = P.admissible(p0, p1, t); adm = adm.float().cpu()
            same = (p1.argmax(1) == t).float().cpu()
            d = P.eri_distance(e0, es).cpu(); r = P.raw_distance(e0, es).cpu()
            rl = (r / e0.flatten(1).norm(dim=1).cpu().clamp_min(1e-12))
            acc["d_adm"] += d * adm; acc["n_adm"] += adm; acc["d_all"] += d; acc["n_same"] += same
            acc["raw_sum"] += r; acc["raw_max"] = torch.maximum(acc["raw_max"], r)
            acc["rel_sum"] += rl; acc["rel_max"] = torch.maximum(acc["rel_max"], rl)
            for tau in TAUS:
                re = rel(e0, es, tau)
                for m, den in [("RIS", rel(x, xs, tau)), ("ROS", rel(z0, z1, tau))]:
                    acc[f"{m}_{tau:g}"] = torch.maximum(acc[f"{m}_{tau:g}"], (re / den.clamp_min(EPS)).cpu() * same)
        for i in range(B):
            na, ns = acc["n_adm"][i].item(), acc["n_same"][i].item()
            rows.append({"model": a.model, "explainer": nm, "sample": int(ids[b + i]), "label": int(y[b + i]),
                         "correct": int(t[i].item() == y[b + i]), "n_adm": int(na), "n_same": int(ns),
                         "delta_adm": acc["d_adm"][i].item() / na if na else np.nan,
                         "delta_all": acc["d_all"][i].item() / a.draws,
                         "avg_sens": acc["raw_sum"][i].item() / a.draws, "max_sens": acc["raw_max"][i].item(),
                         "rel_avg_sens": acc["rel_sum"][i].item() / a.draws, "rel_max_sens": acc["rel_max"][i].item(),
                         **{k: (acc[k][i].item() if ns else np.nan) for k in acc if k[:3] in ("RIS", "ROS")},
                         "attr_norm": e0[i].flatten().norm().item(), "self_noise": sn[i].item()})
        if b == 0: print(f"  [{a.model}] {nm}: first batch {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    print(f"[{a.model}] {nm} done in {time.time()-t0:.0f}s", flush=True)
print("IMAGENET_DONE", a.model, flush=True)
