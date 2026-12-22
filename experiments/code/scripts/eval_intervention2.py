"""Independent-outcome experiment: do change scores detect when the evidence a model
uses moves, while the prediction is preserved?  Ground truth comes from the model
alone (occlusion of known regions), never from explanation maps.

Setup (planted-feature ResNet-18 models of scripts/planted_train.py, no retraining):
each test image receives TWO copies of its class patch in two random cells of the
4x4 grid of 8x8 cells, P1, P2 (redundant evidence). Pairs (x, x') with fresh pixel noise sigma:
  shift     x' = x with one copy removed (its pixels restored to the natural image)
  shift     also with the copy half-faded (alpha = 0.5) for graded evidence changes
  preserve  x' = x with two random patch-sized regions (disjoint from P1, P2) replaced by
            the same regions of another test image: an input change of similar size
            that leaves both copies in place (input change is reported as a placebo score).
Model-only evidence share: r_k(z) = max(0, logit_t(z) - logit_t(z without copy k)),
share(z) = r_1 / (r_1 + r_2) (undefined if r_1 + r_2 < 0.05). A pair is an
EVIDENCE SHIFT if |share(x) - share(x')| >= tau (default 0.25), else evidence-preserving.
Per pair we store every change score at equal compute (two calls per input):
  d (one call each), d_avg (calls averaged), d_corr (corrected ERI distance),
  rel, rel_avg, rel_corr (per-pair sqrt(max(N,0)/M)), raw (Yeh), plus N, M, M', P.

Usage: python scripts/eval_intervention2.py --seed 0 [--n 300] [--sigma 0.02]
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench.planted import patterns, PATCH
from eribench import protocol as P
from eribench.noisecorr import pair_terms

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n", type=int, default=300)
ap.add_argument("--bs", type=int, default=50)
ap.add_argument("--sigma", type=float, default=0.02)
ap.add_argument("--runs", default=os.path.expanduser("~/eri-runs/planted"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "intervention2"))
a = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
outdir = os.path.join(a.out, f"seed{a.seed}"); os.makedirs(outdir, exist_ok=True)
d = load_cifar10(dev)
model = load_for_attribution(os.path.join(a.runs, f"seed{a.seed}", "model.pt"), dev)
pat = patterns().to(dev)

# ---------------------------------------------------------------- build two-copy images
r = np.random.RandomState(500 + a.seed)
pool = r.permutation(10000)[:3 * a.n]
xs = d["x_test"][torch.as_tensor(pool, device=dev)]
ys = d["y_test"][torch.as_tensor(pool, device=dev)]


def grid_positions(k):
    """k distinct cells of the 4x4 grid of 8x8 cells (always fits; no rejection loop)."""
    cells = r.permutation(16)[:k]
    return [np.array([8 * (c // 4), 8 * (c % 4)]) for c in cells]


def mask_at(p):
    m = torch.zeros(1, 32, 32, device=dev); m[:, p[0]:p[0] + PATCH, p[1]:p[1] + PATCH] = 1; return m


X, NAT, M1, M2, MRA, MRB, DON = [], [], [], [], [], [], []
donors = d["x_test"][torch.as_tensor(r.permutation(10000)[:3 * a.n], device=dev)]
for i in range(len(pool)):
    q = grid_positions(6); p1, p2 = q[0], q[1]
    m1, m2 = mask_at(p1), mask_at(p2)
    mra = (mask_at(q[2]) + mask_at(q[3])).clamp(max=1); mrb = (mask_at(q[4]) + mask_at(q[5])).clamp(max=1)
    x = xs[i].clone(); lab = int(ys[i])
    for p in (p1, p2):
        x[:, p[0]:p[0] + PATCH, p[1]:p[1] + PATCH] = pat[lab]
    X.append(x); NAT.append(xs[i]); M1.append(m1); M2.append(m2); MRA.append(mra); MRB.append(mrb); DON.append(donors[i])
X, NAT, M1, M2, MRA, MRB, DON = map(torch.stack, (X, NAT, M1, M2, MRA, MRB, DON))
with torch.no_grad():
    pred = torch.cat([model(X[k:k + 500]).argmax(1) for k in range(0, len(X), 500)])
keep = torch.nonzero(pred == ys).flatten()[:a.n]
X, NAT, M1, M2, MRA, MRB, DON, Y = X[keep], NAT[keep], M1[keep], M2[keep], MRA[keep], MRB[keep], DON[keep], ys[keep]
ids = pool[keep.cpu().numpy()]
print(f"seed {a.seed}: {len(keep)} two-copy images predicted correctly", flush=True)

bg = d["x_train"][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64], device=dev)]
VARIANTS = [("Saliency", 16), ("GradxInput", 16), ("IG", 16), ("DeepLIFT", 16), ("SmoothGrad", 4),
            ("SmoothGrad", 16), ("GradientSHAP", 4), ("GradientSHAP", 16), ("Random", 16)]


def logit_t(z, t):
    with torch.no_grad():
        return model(z).gather(1, t[:, None]).squeeze(1)


def share(z, nat, m1, m2, t):
    l = logit_t(z, t)
    r1 = (l - logit_t(torch.where(m1.bool(), nat, z), t)).clamp_min(0)
    r2 = (l - logit_t(torch.where(m2.bool(), nat, z), t)).clamp_min(0)
    tot = r1 + r2
    return torch.where(tot >= 0.05, r1 / tot.clamp_min(1e-9), torch.full_like(tot, float("nan"))).cpu(), tot.cpu()


# ---------------------------------------------------------------- pairs (shared by all explainers)
g = torch.Generator().manual_seed(9100 + a.seed)
PAIRS = []          # (kind, which, x, x', t-index)
for b in range(0, len(X), a.bs):
    sl = slice(b, b + a.bs)
    x, nat, m1, m2, don, t = X[sl], NAT[sl], M1[sl], M2[sl], DON[sl], Y[sl]
    eps0 = a.sigma * torch.randn(x.shape, generator=g).to(dev)
    x0 = (x + eps0).clamp(0, 1)
    for kind, which, alpha in [("shift", 1, 1.0), ("shift", 2, 1.0), ("shift", 1, 0.5), ("shift", 2, 0.5),
                               ("preserve", 1, 1.0), ("preserve", 2, 1.0)]:
        eps1 = a.sigma * torch.randn(x.shape, generator=g).to(dev)
        if kind == "shift":                       # remove (alpha=1) or half-fade (alpha=.5) one copy
            mk = (m1 if which == 1 else m2) * alpha
            xp = mk * nat + (1 - mk) * x
        else:                                     # replace two random patch-sized regions by a donor image
            mr = (MRA if which == 1 else MRB)[sl]
            xp = torch.where(mr.bool(), don, x)
        xp = (xp + eps1).clamp(0, 1)
        PAIRS.append((b, kind, which, alpha, x0, xp))
pre = {}
for b, kind, which, alpha, x0, xp in PAIRS:
    sl = slice(b, b + a.bs); t = Y[sl]
    with torch.no_grad():
        p0, p1 = torch.softmax(model(x0), 1), torch.softmax(model(xp), 1)
    adm, conf, js = P.admissible(p0, p1, t)
    s0, tot0 = share(x0, NAT[sl], M1[sl], M2[sl], t)
    s1, tot1 = share(xp, NAT[sl], M1[sl], M2[sl], t)
    pre[(b, kind, which, alpha)] = dict(adm=adm.cpu(), conf=conf.cpu(), js=js.cpu(), s0=s0, s1=s1, tot0=tot0, tot1=tot1,
                                 in_change=(xp - x0).flatten(1).norm(dim=1).cpu())

for nm, ns in VARIANTS:
    label = nm if nm not in ("SmoothGrad", "GradientSHAP") else f"{nm}-n{ns}"
    path = os.path.join(outdir, f"{label}.csv")
    if os.path.exists(path): continue
    t0 = time.time(); rows = []
    E = Explainers(model, bg, seed=a.seed, n_samples=ns)
    for b, kind, which, alpha, x0, xp in PAIRS:
        sl = slice(b, b + a.bs); t = Y[sl]; q = pre[(b, kind, which, alpha)]
        A1, A2, B1, B2 = E(nm, x0, t), E(nm, x0, t), E(nm, xp, t), E(nm, xp, t)
        pt = {k: v.detach().cpu() for k, v in pair_terms(A1, A2, B1, B2).items()}
        Ab, Bb = (A1 + A2) / 2, (B1 + B2) / 2
        dd = P.eri_distance(A1, B1).cpu(); da = P.eri_distance(Ab, Bb).cpu()
        raw = P.raw_distance(A1, B1).cpu()
        rel = raw / A1.flatten(1).norm(dim=1).cpu().clamp_min(1e-12)
        rel_avg = (Ab - Bb).flatten(1).norm(dim=1).cpu() / Ab.flatten(1).norm(dim=1).cpu().clamp_min(1e-12)
        for i in range(len(t)):
            M_ = pt["den"][i].item(); N_ = pt["num"][i].item()
            rows.append({"seed": a.seed, "explainer": label, "img": int(ids[b + i]), "kind": kind, "which": which, "alpha": alpha,
                         "admissible": int(q["adm"][i]), "conf_change": q["conf"][i].item(), "js": q["js"][i].item(),
                         "share_x": q["s0"][i].item(), "share_xp": q["s1"][i].item(),
                         "evid_x": q["tot0"][i].item(), "evid_xp": q["tot1"][i].item(),
                         "input_change": q["in_change"][i].item(),
                         "d": dd[i].item(), "d_avg": da[i].item(), "d_corr": pt["d_corr"][i].item(),
                         "d_corr_undefined": int(pt["d_corr_undefined"][i]), "d_corr_clipped": int(pt["d_corr_clipped"][i]),
                         "raw": raw[i].item(), "rel": rel[i].item(), "rel_avg": rel_avg[i].item(),
                         "rel_corr": (max(N_, 0) / M_) ** .5 if M_ > 0 else float("nan"),
                         "num": N_, "den": M_, "den2": pt["den2"][i].item(), "cross": pt["cross"][i].item(),
                         "sn_d": P.eri_distance(A1[i:i + 1], A2[i:i + 1]).item()})
    pd.DataFrame(rows).to_csv(path + ".tmp", index=False); os.replace(path + ".tmp", path)
    print(f"[intervention2 seed{a.seed}] {label} done in {time.time()-t0:.0f}s", flush=True)
print("INTERVENTION2_DONE", a.seed, flush=True)
