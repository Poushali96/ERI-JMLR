"""ERI-M with two independent calls per checkpoint (planned 2026-11-26 before running).
Question: does explainer self-noise confound the model-update axis, and does the correction change
the ERI-M comparison between stochastic and deterministic explainers?
Same protocol as scripts/eval_cifar.py --part modelevo: fixed test images (EVAL_SEED 777, first --n),
adjacent epochs e -> e+1 for e in 25..29, target = class predicted by epoch e, admissible if
P.admissible(p_e, p_{e+1}, t). Per pair: one-call d, self-noise, two-call-averaged d, corrected d_hat.
Usage: python scripts/eval_cifar_m_twocall.py --seed 0 [--n 200]"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench.noisecorr import pair_terms
from eribench import protocol as P
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--n", type=int, default=200)
ap.add_argument("--bs", type=int, default=50); ap.add_argument("--runs", default=os.path.expanduser("~/eri-runs/cifar"))
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "cifar_m_twocall")); a = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); data = load_cifar10(dev)
ck = lambda e: os.path.join(a.runs, f"seed{a.seed}", "ckpt", f"epoch{e:03d}.pt")
test_idx = np.random.RandomState(777).permutation(10000)[:a.n]; bg = data["x_train"][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64], device=dev)]
X = data["x_test"][torch.as_tensor(test_idx, device=dev)]
out = os.path.join(a.out, f"seed{a.seed}"); os.makedirs(out, exist_ok=True)
for name in ["Saliency", "IG", "SmoothGrad", "GradientSHAP"]:
    dest = os.path.join(out, f"{name}.csv")
    if os.path.exists(dest): continue
    t0 = time.time(); rows = []
    for e in range(25, 30):
        m0, m1 = load_for_attribution(ck(e), dev), load_for_attribution(ck(e + 1), dev)
        E0, E1 = Explainers(m0, bg, seed=a.seed * 100 + e), Explainers(m1, bg, seed=a.seed * 100 + e + 50)
        for k in range(0, len(X), a.bs):
            x = X[k:k + a.bs]
            with torch.no_grad(): p0, p1 = torch.softmax(m0(x), 1), torch.softmax(m1(x), 1)
            t = p0.argmax(1); adm = P.admissible(p0, p1, t)[0].cpu()
            A1, A2, B1, B2 = E0(name, x, t), E0(name, x, t), E1(name, x, t), E1(name, x, t)
            pt = {kk: v.detach().cpu() for kk, v in pair_terms(A1, A2, B1, B2).items()}
            d1 = P.eri_distance(A1, B1).cpu(); da = P.eri_distance((A1 + A2) / 2, (B1 + B2) / 2).cpu(); sn = P.eri_distance(A1, A2).cpu()
            for i in range(len(x)):
                rows.append(dict(seed=a.seed, explainer=name, epoch=e, sample=int(test_idx[k + i]), admissible=int(adm[i]),
                                 d=d1[i].item(), sn=sn[i].item(), d_avg=da[i].item(), d_corr=pt["d_corr"][i].item(),
                                 clipped=int(pt["d_corr_clipped"][i]), undefined=int(pt["d_corr_undefined"][i])))
    pd.DataFrame(rows).to_csv(dest + ".tmp", index=False); os.replace(dest + ".tmp", dest)
    print(f"FINISHED seed{a.seed} {name} {time.time()-t0:.0f}s", flush=True)
