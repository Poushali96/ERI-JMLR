"""ERI-Bench-v2 CIFAR-10 evaluation. Writes per-sample CSVs (one file per
seed/part/explainer, so it is resumable at that granularity).

Parts
  final     : epoch-30 model, 500 fixed test images; ERI-S (Gaussian sigma
              0.01, 0.03; 8 draws each) and ERI-D (six shifts), plus the
              Yeh et al. avg/max-sensitivity comparators and explainer self-noise.
  modelevo  : ERI-M over adjacent checkpoints epochs 15..30 on the same 500
              test images, admissibility judged on the two models' outputs.
  ckptsel   : checkpoint-selection study. For epochs {15,18,21,24,26,...,30}:
              selection signals on 200 validation images (ERI-S sigma 0.02,
              8 draws, + comparators) and held-out outcome on 300 test images
              (ERI-D under the six shifts).

Usage: python scripts/eval_cifar.py --seed 0 --part final [--n 500] [--explainers IG,Saliency]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench import protocol as P

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--part", choices=["final", "modelevo", "ckptsel"], required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--bs", type=int, default=50)
ap.add_argument("--explainers", default=",".join(Explainers.names))
ap.add_argument("--runs", default=os.path.expanduser("~/eri-runs/cifar"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "cifar"))
ap.add_argument("--ckpt-final", type=int, default=30)
a = ap.parse_args()

dev = torch.device("mps" if torch.backends.mps.is_available() else
                   "cuda" if torch.cuda.is_available() else "cpu")
data = load_cifar10(dev)
ck = lambda e: os.path.join(a.runs, f"seed{a.seed}", "ckpt", f"epoch{e:03d}.pt")
outdir = os.path.join(a.out, f"seed{a.seed}")
os.makedirs(outdir, exist_ok=True)
EVAL_SEED = 777
test_idx = np.random.RandomState(EVAL_SEED).permutation(10000)
val_idx = np.random.RandomState(EVAL_SEED + 1).permutation(5000)
bg_idx = np.random.RandomState(EVAL_SEED + 2).permutation(45000)[:64]
background = data["x_train"][torch.as_tensor(bg_idx, device=dev)]


# ---------------------------------------------------------------- transforms
def gauss(sigma):
    def f(x, g):
        return (x + sigma * torch.randn(x.shape, generator=g).to(x.device)).clamp(0, 1)
    return f


def salt_pepper(frac):
    def f(x, g):
        u = torch.rand((x.shape[0], 1, 32, 32), generator=g).to(x.device).expand_as(x)
        return torch.where(u < frac / 2, torch.zeros_like(x), torch.where(u > 1 - frac / 2, torch.ones_like(x), x))
    return f


def occlude(x, g):
    x = x.clone(); x[:, :, 12:20, 12:20] = 0.5; return x


SHIFTS = [  # ERI-D: declared non-adversarial shifts, one severity each
    ("D_gaussian_noise", gauss(0.04), 1),
    ("D_brightness", lambda x, g: (x + 0.15).clamp(0, 1), 1),
    ("D_contrast", lambda x, g: ((x - x.mean((1, 2, 3), keepdim=True)) * 0.7 + x.mean((1, 2, 3), keepdim=True)).clamp(0, 1), 1),
    ("D_blur", lambda x, g: TF.gaussian_blur(x, [3, 3], [0.8, 0.8]), 1),
    ("D_occlusion", occlude, 1),
    ("D_salt_pepper", salt_pepper(0.02), 1),
]


@torch.no_grad()
def probs(model, x):
    return torch.softmax(model(x), 1)


def perturb_eval(model, E, name, X, transforms, ids, extra):
    """Per-sample ERI rows for explainer `name` under a list of transforms."""
    rows = []
    g = torch.Generator(device="cpu").manual_seed(a.seed * 7919 + 13)
    for k in range(0, X.shape[0], a.bs):
        x = X[k:k + a.bs]; idb = ids[k:k + a.bs]
        p0 = probs(model, x); t = p0.argmax(1)
        g0 = E(name, x, t)
        self_noise = P.eri_distance(g0, E(name, x, t)).cpu() if name in E.stochastic else torch.zeros(len(x))
        for label, fn, draws in transforms:
            d_adm = torch.zeros(len(x)); n_adm = torch.zeros(len(x)); d_all = torch.zeros(len(x))
            raw_sum = torch.zeros(len(x)); raw_max = torch.zeros(len(x)); ovl = torch.zeros(len(x))
            for _ in range(draws):
                xs = fn(x, g)
                q = probs(model, xs)
                adm, _, _ = P.admissible(p0, q, t)
                gs = E(name, xs, t)
                d = P.eri_distance(g0, gs).cpu(); r = P.raw_distance(g0, gs).cpu()
                o = P.topk_overlap(g0, gs).cpu(); adm = adm.cpu().float()
                d_adm += d * adm; n_adm += adm; d_all += d
                raw_sum += r; raw_max = torch.maximum(raw_max, r); ovl += o * adm
            for i in range(len(x)):
                na = n_adm[i].item()
                rows.append({**extra, "explainer": name, "transform": label, "sample": int(idb[i]),
                             "pred": int(t[i]), "n_draws": draws, "n_adm": int(na),
                             "delta_adm": d_adm[i].item() / na if na > 0 else np.nan,
                             "delta_all": d_all[i].item() / draws,
                             "topk_overlap_adm": ovl[i].item() / na if na > 0 else np.nan,
                             "avg_sens": raw_sum[i].item() / draws, "max_sens": raw_max[i].item(),
                             "attr_norm": g0[i].flatten().norm().item(),
                             "self_noise": self_noise[i].item()})
    return rows


def save(rows, path):
    df = pd.DataFrame(rows); df.to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)


names = a.explainers.split(",")
T0 = time.time()

if a.part == "final":
    model = load_for_attribution(ck(a.ckpt_final), dev)
    ids = test_idx[:a.n]; X = data["x_test"][torch.as_tensor(ids, device=dev)]
    tr = [("S_gauss_0.01", gauss(0.01), 8), ("S_gauss_0.03", gauss(0.03), 8)] + SHIFTS
    for nm in names:
        path = os.path.join(outdir, f"final_{nm}.csv")
        if os.path.exists(path): continue
        t0 = time.time(); E = Explainers(model, background, seed=a.seed)
        save(perturb_eval(model, E, nm, X, tr, ids, {"seed": a.seed, "epoch": a.ckpt_final, "split": "test"}), path)
        print(f"[final seed{a.seed}] {nm} done in {time.time()-t0:.0f}s", flush=True)

elif a.part == "ckptsel":
    # 15-24: under-trained reference points; 26-30: the near-tied candidates
    # (all within 0.5% of the best validation accuracy for every seed)
    epochs = [15, 18, 21, 24, 26, 27, 28, 29, 30]
    vids = val_idx[:200]; Xv = data["x_val"][torch.as_tensor(vids, device=dev)]
    tids = test_idx[:300]; Xt = data["x_test"][torch.as_tensor(tids, device=dev)]
    for ep in epochs:
        model = load_for_attribution(ck(ep), dev)
        for nm in names:
            path = os.path.join(outdir, f"ckptsel_ep{ep:03d}_{nm}.csv")
            if os.path.exists(path): continue
            t0 = time.time(); E = Explainers(model, background, seed=a.seed)
            rows = perturb_eval(model, E, nm, Xv, [("S_gauss_0.02", gauss(0.02), 8)], vids,
                                {"seed": a.seed, "epoch": ep, "split": "val"})
            rows += perturb_eval(model, E, nm, Xt, SHIFTS, tids, {"seed": a.seed, "epoch": ep, "split": "test"})
            save(rows, path)
            print(f"[ckptsel seed{a.seed} ep{ep}] {nm} done in {time.time()-t0:.0f}s", flush=True)
        acc_path = os.path.join(outdir, f"ckptsel_ep{ep:03d}_accuracy.csv")
        if not os.path.exists(acc_path):
            res = {}
            for sp in ["val", "test"]:
                xx, yy = data[f"x_{sp}"], data[f"y_{sp}"]
                c = sum((probs(model, xx[i:i+1000]).argmax(1) == yy[i:i+1000]).sum().item() for i in range(0, len(yy), 1000))
                res[f"{sp}_acc"] = c / len(yy)
            save([{"seed": a.seed, "epoch": ep, **res}], acc_path)

elif a.part == "modelevo":
    epochs = list(range(15, 31))
    ids = test_idx[:a.n]; X = data["x_test"][torch.as_tensor(ids, device=dev)]
    for nm in names:
        path = os.path.join(outdir, f"modelevo_{nm}.csv")
        if os.path.exists(path): continue
        t0 = time.time(); rows = []; prev = None
        for ep in epochs:
            # distinct seed per checkpoint, so the Random control draws a fresh map
            model = load_for_attribution(ck(ep), dev); E = Explainers(model, background, seed=a.seed * 1000 + ep)
            P_ep, G_ep, T_ep = [], [], []
            for k in range(0, X.shape[0], a.bs):
                x = X[k:k + a.bs]; p = probs(model, x)
                P_ep.append(p); T_ep.append(p.argmax(1))
                # each checkpoint explains its own predicted class; a class change makes
                # the pair inadmissible, so d for such pairs only enters all-pairs summaries
                G_ep.append(E(nm, x, p.argmax(1)))
            if prev is not None:
                for b in range(len(G_ep)):
                    p_old, g_old, t_old = prev[0][b], prev[1][b], prev[2][b]
                    adm, conf, js = P.admissible(p_old, P_ep[b], t_old)
                    d = P.eri_distance(g_old, G_ep[b]).cpu(); r = P.raw_distance(g_old, G_ep[b]).cpu()
                    o = P.topk_overlap(g_old, G_ep[b]).cpu()
                    for i in range(len(d)):
                        rows.append({"seed": a.seed, "explainer": nm, "epoch_from": ep - 1, "epoch_to": ep,
                                     "sample": int(ids[b * a.bs + i]), "admissible": bool(adm[i]),
                                     "conf_change": conf[i].item(), "js": js[i].item(), "d": d[i].item(),
                                     "raw": r[i].item(), "topk_overlap": o[i].item()})
            prev = (P_ep, G_ep, T_ep)
        save(rows, path)
        print(f"[modelevo seed{a.seed}] {nm} done in {time.time()-t0:.0f}s", flush=True)

print(f"part {a.part} seed {a.seed} finished in {time.time()-T0:.0f}s", flush=True)
