"""Relative stability (Agarwal et al., 2022, "Rethinking Stability for
Attribution-based Explanations") next to ERI-S and max-sensitivity, computed on
the SAME perturbation draws for the epoch-30 CIFAR-10 models.

For a reference input x with explanation e = g(x) and a perturbation x' with the
same predicted class (their neighbourhood condition), with element-wise ratios:
    r_e  = || (e - e') / e ||_2
    RIS  = r_e / max(|| (x - x') / x ||_2, eps)
    RRS  = r_e / max(|| (h - h') / h ||_2, eps)   h = penultimate (avg-pool) features
    ROS  = r_e / max(|| (z - z') / z ||_2, eps)   z = logits
and the per-input score is the max over the same-class draws.
Element-wise ratios use a denominator guard: entries with |den| < tau are
replaced by tau * sign (sign(0) := +1). Because the scores depend on this guard,
they are computed for tau in {1e-8, 1e-4, 1e-2}; eps = 1e-4.
We also store ERI-S Delta (admissible pairs), all-pairs Delta, AvgSens, MaxSens,
attribution norm and self-noise for the same draws.

Usage: python scripts/eval_cifar_relstab.py --seed 0 [--n 500] [--sigma 0.03]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench import protocol as P

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--bs", type=int, default=50)
ap.add_argument("--sigma", type=float, default=0.03)
ap.add_argument("--draws", type=int, default=8)
ap.add_argument("--explainers", default=",".join(Explainers.names))
ap.add_argument("--runs", default=os.path.expanduser("~/eri-runs/cifar"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "cifar"))
a = ap.parse_args()
TAUS, EPS = [1e-8, 1e-4, 1e-2], 1e-4

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
data = load_cifar10(dev)
outdir = os.path.join(a.out, f"seed{a.seed}"); os.makedirs(outdir, exist_ok=True)
model = load_for_attribution(os.path.join(a.runs, f"seed{a.seed}", "ckpt", "epoch030.pt"), dev)
feats = {}
model[1].avgpool.register_forward_hook(lambda m, i, o: feats.__setitem__("h", o.flatten(1).detach()))
ids = np.random.RandomState(777).permutation(10000)[:a.n]          # same 500 test images as eval_cifar.py
X = data["x_test"][torch.as_tensor(ids, device=dev)]
bg = data["x_train"][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64], device=dev)]


def guard(v, tau):
    s = torch.where(v >= 0, torch.ones_like(v), -torch.ones_like(v))
    return torch.where(v.abs() < tau, tau * s, v)


def rel(a_, b_, tau):
    a_, b_ = a_.flatten(1), b_.flatten(1)
    return ((a_ - b_) / guard(a_, tau)).norm(dim=1)


@torch.no_grad()
def fwd(x):
    z = model(x); return z, torch.softmax(z, 1), feats["h"]


for nm in a.explainers.split(","):
    path = os.path.join(outdir, f"relstab_{nm}.csv")
    if os.path.exists(path): continue
    t0 = time.time(); E = Explainers(model, bg, seed=a.seed); rows = []
    g = torch.Generator().manual_seed(a.seed * 104729 + 1)
    for k in range(0, len(X), a.bs):
        x = X[k:k + a.bs]; z0, p0, h0 = fwd(x); t = p0.argmax(1)
        e0 = E(nm, x, t)
        sn = P.eri_distance(e0, E(nm, x, t)).cpu() if nm in E.stochastic else torch.zeros(len(x))
        B = len(x); acc = {k_: torch.zeros(B) for k_ in ["d_adm", "n_adm", "d_all", "raw_sum", "raw_max", "n_same"]
                           + [f"{m}_{tau:g}" for m in ["RIS", "RRS", "ROS"] for tau in TAUS]}
        for _ in range(a.draws):
            xs = (x + a.sigma * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1)
            z1, p1, h1 = fwd(xs); es = E(nm, xs, t)
            adm, _, _ = P.admissible(p0, p1, t); adm = adm.cpu().float()
            same = (p1.argmax(1) == t).cpu().float()
            d = P.eri_distance(e0, es).cpu(); r = P.raw_distance(e0, es).cpu()
            for tau in TAUS:
                re = rel(e0, es, tau)
                for m, den in [("RIS", rel(x, xs, tau)), ("RRS", rel(h0, h1, tau)), ("ROS", rel(z0, z1, tau))]:
                    v = (re / den.clamp_min(EPS)).cpu()
                    acc[f"{m}_{tau:g}"] = torch.maximum(acc[f"{m}_{tau:g}"], v * same)   # max over same-class draws
            acc["d_adm"] += d * adm; acc["n_adm"] += adm; acc["d_all"] += d
            acc["raw_sum"] += r; acc["raw_max"] = torch.maximum(acc["raw_max"], r)
            acc["n_same"] += same
        for i in range(B):
            na, ns = acc["n_adm"][i].item(), acc["n_same"][i].item()
            rows.append({"seed": a.seed, "explainer": nm, "sample": int(ids[k + i]), "n_adm": int(na), "n_same": int(ns),
                         "delta_adm": acc["d_adm"][i].item() / na if na else np.nan,
                         "delta_all": acc["d_all"][i].item() / a.draws,
                         "avg_sens": acc["raw_sum"][i].item() / a.draws, "max_sens": acc["raw_max"][i].item(),
                         **{k_: (acc[k_][i].item() if ns else np.nan) for k_ in acc if k_[:3] in ("RIS", "RRS", "ROS")},
                         "attr_norm": e0[i].flatten().norm().item(), "self_noise": sn[i].item()})
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    print(f"[relstab seed{a.seed}] {nm} done in {time.time()-t0:.0f}s", flush=True)
print("RELSTAB_DONE", a.seed, flush=True)
