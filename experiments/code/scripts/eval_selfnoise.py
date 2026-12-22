"""Self-noise study: how stability scores of stochastic explainers depend on the
number of averaged samples n, and whether the noise-corrected estimator removes
that dependence (eribench/noisecorr.py).

For every image and perturbation draw (Gaussian, sigma, same predicted class
required), four explainer calls are made: two at x, two at x'. Per image we store,
averaged over draws: raw relative sensitivity (Captum/Quantus style, one call
each), its max over draws, ERI distance d, self-noise (relative and ERI units),
and the numerator/denominator of the corrected estimator.

Usage:
  python scripts/eval_selfnoise.py --dataset cifar --seed 0 [--n 100] [--nsamples 4,16,64,256]
  python scripts/eval_selfnoise.py --dataset imagenet --model resnet50 [...]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.explainers import Explainers
from eribench import protocol as P
from eribench.noisecorr import pair_terms

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["cifar", "imagenet"], required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--model", default="resnet18_cifar")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--bs", type=int, default=25)
ap.add_argument("--draws", type=int, default=4)
ap.add_argument("--sigma", type=float, default=0.03)
ap.add_argument("--nsamples", default="4,16,64,256")
ap.add_argument("--stochastic", default="SmoothGrad,GradientSHAP")
ap.add_argument("--deterministic", default="Saliency,IG")
ap.add_argument("--internal-bs", type=int, default=1024)
ap.add_argument("--ig-steps", type=int, default=32)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "selfnoise"))
a = ap.parse_args()

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
if a.dataset == "cifar":
    from eribench.cifar_data import load_cifar10
    from eribench.models import load_for_attribution
    data = load_cifar10(dev)
    model = load_for_attribution(os.path.expanduser(f"~/eri-runs/cifar/seed{a.seed}/ckpt/epoch030.pt"), dev)
    ids = np.random.RandomState(777).permutation(10000)[:a.n]
    X = data["x_test"][torch.as_tensor(ids, device=dev)]
    bg = data["x_train"][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64], device=dev)]
    tag = f"cifar_seed{a.seed}"
else:
    from eribench.imagenet import load_model, load_images
    model = load_model(a.model, dev)
    X, ids, bg = load_images(a.n, dev, seed=a.seed)
    tag = f"imagenet_{a.model}_seed{a.seed}"
os.makedirs(a.out, exist_ok=True)

jobs = [(e, k) for e in a.stochastic.split(",") if e for k in map(int, a.nsamples.split(","))]
jobs += [(e, 0) for e in a.deterministic.split(",") if e]
def run_job(nm, k, path):
    t0 = time.time(); rows = []
    E = Explainers(model, bg, seed=a.seed, n_samples=max(k, 1), ig_steps=a.ig_steps, internal_bs=a.internal_bs)
    g = torch.Generator().manual_seed(a.seed * 7 + 3)
    for b in range(0, len(X), a.bs):
        x = X[b:b + a.bs]
        with torch.no_grad(): p0 = torch.softmax(model(x), 1)
        t = p0.argmax(1)
        A1, A2 = E(nm, x, t), E(nm, x, t)
        KEYS = ["num", "den", "den2", "cross", "raw_rel", "sn_rel", "d", "sn_d", "d_avg", "avg_rel"]
        acc = {key: torch.zeros(len(x)) for key in KEYS + ["cnt", "dc_sum", "dc_cnt", "dc_undef", "dc_clip"]}
        raw_max = torch.zeros(len(x))
        for _ in range(a.draws):
            xs = (x + a.sigma * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1) if a.dataset == "cifar" \
                else x + a.sigma * torch.randn(x.shape, generator=g).to(dev)
            with torch.no_grad(): p1 = torch.softmax(model(xs), 1)
            keep = (p1.argmax(1) == t).float().cpu()
            B1, B2 = E(nm, xs, t), E(nm, xs, t)
            pt = {kk: v.detach().cpu() for kk, v in pair_terms(A1, A2, B1, B2).items()}
            d = P.eri_distance(A1, B1).cpu(); snd = P.eri_distance(A1, A2).cpu()
            Ab, Bb = (A1 + A2) / 2, (B1 + B2) / 2          # equal-compute baseline: average the two calls
            d_avg = P.eri_distance(Ab, Bb).cpu()
            avg_rel = ((Ab - Bb).flatten(1).norm(dim=1) / Ab.flatten(1).norm(dim=1).clamp_min(1e-12)).cpu()
            for key, v in [("num", pt["num"]), ("den", pt["den"]), ("den2", pt["den2"]), ("cross", pt["cross"]),
                           ("raw_rel", pt["raw_rel"]), ("sn_rel", pt["sn_rel"]), ("d", d), ("sn_d", snd),
                           ("d_avg", d_avg), ("avg_rel", avg_rel)]:
                acc[key] += v * keep
            dc_ok = keep * (1 - pt["d_corr_undefined"])
            acc["dc_sum"] += torch.nan_to_num(pt["d_corr"]) * dc_ok; acc["dc_cnt"] += dc_ok
            acc["dc_undef"] += pt["d_corr_undefined"] * keep; acc["dc_clip"] += pt["d_corr_clipped"] * keep
            acc["cnt"] += keep
            raw_max = torch.maximum(raw_max, pt["raw_rel"] * keep)
        for i in range(len(x)):
            c = acc["cnt"][i].item()
            if c == 0: continue
            rows.append({"tag": tag, "explainer": nm, "n_samples": k, "sample": int(ids[b + i]), "n_kept": int(c),
                         **{key: acc[key][i].item() / c for key in KEYS},
                         "d_corr": acc["dc_sum"][i].item() / acc["dc_cnt"][i].item() if acc["dc_cnt"][i] > 0 else float("nan"),
                         "d_corr_undef_frac": acc["dc_undef"][i].item() / c, "d_corr_clip_frac": acc["dc_clip"][i].item() / c,
                         "raw_rel_max": raw_max[i].item()})
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    print(f"[{tag}] {nm} n={k} done in {time.time()-t0:.0f}s", flush=True)


for nm, k in jobs:
    path = os.path.join(a.out, f"{tag}_{nm}_n{k}.csv")
    if os.path.exists(path): continue
    try:
        run_job(nm, k, path)
    except RuntimeError as err:          # e.g. out of memory: record it and continue
        print(f"[{tag}] {nm} n={k} FAILED: {str(err)[:120]}", flush=True)
        if dev.type == "mps": torch.mps.empty_cache()
print("SELFNOISE_DONE", tag, flush=True)
