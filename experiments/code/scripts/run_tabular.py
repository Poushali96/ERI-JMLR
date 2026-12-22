"""ERI-Bench-v2 tabular / time-series experiments (HAR, EEG Eye State, Synthetic).
Runs on CPU. One call = one dataset x one seed; writes
results/<dataset>/seed<k>/{S,R,T,M,support}.csv plus model_summary.csv.
Skips a seed whose DONE marker exists.

Model: MLP with two hidden layers of width 128 (ReLU), Adam lr 1e-3,
weight decay 1e-4, batch 128, 30 epochs; a checkpoint is kept after every
epoch. ERI-S/R/T and support use the epoch-30 model; ERI-M compares adjacent
checkpoints over epochs 20..30.

Axes (500 test rows, or all available pairs up to 500 for ERI-T):
  S : Gaussian noise sigma in {0.05, 0.1} (standardized units), 8 draws each,
      with Yeh et al. avg/max-sensitivity on the same draws.
  R : for each declared feature pair (i, j, sign): C_a x sets
      x_j <- (1-a) x_j + a * sign * x_i ; a in {0, 0.5, 0.9} compared with the
      exact-redundancy reference a = 1. Reported with the group projection
      P_R (attributions of i and j summed) and without it.
  T : consecutive test windows of the same subject/recording and true label.
  M : adjacent checkpoints, epochs 20..30.
  support (synthetic only): share of |attribution| mass on the true support.
Admissibility everywhere: eribench.protocol.admissible.

Usage: python scripts/run_tabular.py --dataset har --seed 0
"""
import argparse, os, sys, time, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.tabular_data import LOADERS
from eribench.explainers_tab import TabExplainers
from eribench import protocol as P

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=list(LOADERS), required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--explainers", default=",".join(TabExplainers.names))
ap.add_argument("--threads", type=int, default=3)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
a = ap.parse_args()
torch.set_num_threads(a.threads)

outdir = os.path.join(a.out, a.dataset, f"seed{a.seed}")
os.makedirs(outdir, exist_ok=True)
if os.path.exists(os.path.join(outdir, "DONE")):
    print("already done", outdir); sys.exit(0)
T0 = time.time()
D = LOADERS[a.dataset](seed=a.seed) if a.dataset == "synth" else LOADERS[a.dataset]()
t = lambda z: torch.as_tensor(z)
Xtr, ytr, Xva, yva, Xte, yte = (t(D[k]) for k in ["x_train", "y_train", "x_val", "y_val", "x_test", "y_test"])
n_cls = int(ytr.max()) + 1

# ------------------------------------------------------------------ training
torch.manual_seed(a.seed); np.random.seed(a.seed)
model = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                      nn.Linear(128, n_cls))
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
ckpts, log = [], []
for ep in range(a.epochs):
    model.train(); perm = torch.randperm(len(ytr))
    for k in range(0, len(ytr), 128):
        i = perm[k:k + 128]; loss = F.cross_entropy(model(Xtr[i]), ytr[i])
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        va = (model(Xva).argmax(1) == yva).float().mean().item()
        te = (model(Xte).argmax(1) == yte).float().mean().item()
    log.append({"epoch": ep + 1, "val_acc": va, "test_acc": te}); ckpts.append(copy.deepcopy(model.state_dict()))
pd.DataFrame(log).to_csv(os.path.join(outdir, "training_log.csv"), index=False)
model.load_state_dict(ckpts[-1]); model.eval()


def mk(sd):
    m = copy.deepcopy(model); m.load_state_dict(sd); return m.eval()


@torch.no_grad()
def probs(m, x):
    return torch.softmax(m(x), 1)


rs = np.random.RandomState(777 + a.seed)
ids = rs.permutation(len(yte))[:a.n]
X = Xte[ids]
bg = Xtr[torch.as_tensor(np.random.RandomState(5).permutation(len(ytr))[:64])]
names = a.explainers.split(",")
p0 = probs(model, X); tgt = p0.argmax(1)
G0 = {}
rows_S, rows_R, rows_T, rows_M, rows_sup = [], [], [], [], []
g = torch.Generator().manual_seed(a.seed * 31 + 7)

for nm in names:
    E = TabExplainers(model, bg, seed=a.seed)
    g0 = E(nm, X, tgt); G0[nm] = g0
    self_noise = P.eri_distance(g0, E(nm, X, tgt)) if nm in E.stochastic else torch.zeros(len(X))
    # ---------------- ERI-S
    for sigma in [0.05, 0.1]:
        d_adm = torch.zeros(len(X)); n_adm = torch.zeros(len(X)); d_all = torch.zeros(len(X))
        rsum = torch.zeros(len(X)); rmax = torch.zeros(len(X))
        for _ in range(8):
            xs = X + sigma * torch.randn(X.shape, generator=g)
            adm, _, _ = P.admissible(p0, probs(model, xs), tgt); adm = adm.float()
            gs = E(nm, xs, tgt); d = P.eri_distance(g0, gs); r = P.raw_distance(g0, gs)
            d_adm += d * adm; n_adm += adm; d_all += d; rsum += r; rmax = torch.maximum(rmax, r)
        for i in range(len(X)):
            na = n_adm[i].item()
            rows_S.append({"explainer": nm, "sigma": sigma, "sample": int(ids[i]), "n_adm": int(na),
                           "delta_adm": d_adm[i].item() / na if na else np.nan, "delta_all": d_all[i].item() / 8,
                           "avg_sens": rsum[i].item() / 8, "max_sens": rmax[i].item(),
                           "attr_norm": g0[i].norm().item(), "self_noise": self_noise[i].item()})
    # ---------------- ERI-R
    for (fi, fj, sgn) in D["redundancy_pairs"]:
        def C(alpha):
            xc = X.clone(); xc[:, fj] = (1 - alpha) * X[:, fj] + alpha * sgn * X[:, fi]; return xc
        x1 = C(1.0); p1 = probs(model, x1); g1 = E(nm, x1, tgt)
        def proj(gm):
            gm = gm.clone(); gm[:, fi] = gm[:, fi] + gm[:, fj]; gm[:, fj] = 0; return gm
        for alpha in [0.0, 0.5, 0.9]:
            xa = C(alpha); pa = probs(model, xa); ga = E(nm, xa, tgt)
            adm, _, _ = P.admissible(pa, p1, tgt)
            adm = adm & (pa.argmax(1) == tgt)
            dp = P.eri_distance(proj(ga), proj(g1)); du = P.eri_distance(ga, g1)
            for i in range(len(X)):
                rows_R.append({"explainer": nm, "pair": f"{fi}-{fj}", "alpha": alpha, "sample": int(ids[i]),
                               "admissible": bool(adm[i]), "d_projected": dp[i].item(), "d_unprojected": du[i].item()})
    # ---------------- ERI-T
    if D["temporal_pairs"] is not None:
        tp = D["temporal_pairs"][rs.permutation(len(D["temporal_pairs"]))[:a.n]]
        xa, xb = Xte[torch.as_tensor(tp[:, 0])], Xte[torch.as_tensor(tp[:, 1])]
        pa, pb = probs(model, xa), probs(model, xb); ta = pa.argmax(1)
        adm, conf, js = P.admissible(pa, pb, ta)
        ga, gb = E(nm, xa, ta), E(nm, xb, pb.argmax(1))
        d = P.eri_distance(ga, gb); r = P.raw_distance(ga, gb); dx = (xb - xa).norm(dim=1)
        for i in range(len(tp)):
            rows_T.append({"explainer": nm, "t": int(tp[i, 0]), "admissible": bool(adm[i]), "d": d[i].item(),
                           "raw": r[i].item(), "input_change": dx[i].item(), "conf_change": conf[i].item(),
                           "js": js[i].item()})
    # ---------------- ERI-M (epochs 20..30)
    prev = None
    for ep in range(20, a.epochs + 1):
        # distinct seed per checkpoint, so the Random control draws a fresh map
        m = mk(ckpts[ep - 1]); Em = TabExplainers(m, bg, seed=a.seed * 1000 + ep)
        pm = probs(m, X); gm = Em(nm, X, pm.argmax(1))
        if prev is not None:
            adm, conf, js = P.admissible(prev[0], pm, prev[0].argmax(1))
            d = P.eri_distance(prev[1], gm)
            for i in range(len(X)):
                rows_M.append({"explainer": nm, "epoch_from": ep - 1, "epoch_to": ep, "sample": int(ids[i]),
                               "admissible": bool(adm[i]), "d": d[i].item(), "conf_change": conf[i].item(),
                               "js": js[i].item()})
        prev = (pm, gm)
    # ---------------- support recovery (synthetic)
    if D["support"] is not None:
        mass = g0.abs(); share = mass[:, D["support"]].sum(1) / mass.sum(1).clamp_min(1e-12)
        top4 = mass.topk(4, 1).indices
        hit = torch.tensor([len(set(r.tolist()) & set(D["support"])) / 4 for r in top4])
        for i in range(len(X)):
            rows_sup.append({"explainer": nm, "sample": int(ids[i]), "support_mass": share[i].item(),
                             "top4_precision": hit[i].item()})
    print(f"[{a.dataset} seed{a.seed}] {nm} done ({time.time()-T0:.0f}s)", flush=True)

meta = {"dataset": D["name"], "seed": a.seed, "test_acc": log[-1]["test_acc"], "val_acc": log[-1]["val_acc"],
        "n_features": Xtr.shape[1], "redundancy_pairs": str(D["redundancy_pairs"]), "seconds": time.time() - T0}
for nm_, rows in [("S", rows_S), ("R", rows_R), ("T", rows_T), ("M", rows_M), ("support", rows_sup)]:
    if rows:
        df = pd.DataFrame(rows); df.insert(0, "seed", a.seed); df.insert(0, "dataset", D["name"])
        df.to_csv(os.path.join(outdir, f"{nm_}.csv"), index=False)
pd.DataFrame([meta]).to_csv(os.path.join(outdir, "model_summary.csv"), index=False)
open(os.path.join(outdir, "DONE"), "w").write("ok\n")
print(f"[{a.dataset} seed{a.seed}] finished in {time.time()-T0:.0f}s, test acc {log[-1]['test_acc']:.3f}", flush=True)
