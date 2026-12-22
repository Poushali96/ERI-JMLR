"""Independent high-sample reference for estimator accuracy on ImageNetV2 (planned 2026-11-26,
before any result). Question: at equal compute, does the noise-corrected estimator recover the
population change of the mean attribution map better than one-call and two-call-averaged scores?

Per image (fixed seed, not selected by outcome): x' = x + sigma*eps; keep admissible pairs.
Reference: 8 independent calls of n_ref samples per side (4 at x, 4 at x'), split into two halves
(refA, refB: 2+2 calls each) to measure reference uncertainty; the final reference pools the halves
(2+2 calls of 2*n_ref). Targets: d(mu(x), mu(x')) and R = ||mu - mu'|| / ||mu||.
Low budget (n in {4, 16}, `reps` independent replicates): A1,A2 at x, B1,B2 at x' (n each), plus one
call of 2n per side (C, D) so one-call scores can be compared at equal compute (2n per side).
Usage: python scripts/eval_imagenet_reference.py --model resnet50
"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eribench.imagenet import load_model, load_images
from eribench.explainers import Explainers
from eribench.noisecorr import pair_terms
from eribench import protocol as P
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--n_img", type=int, default=30)
ap.add_argument("--sigma", type=float, default=0.03); ap.add_argument("--n_ref", type=int, default=256)
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--explainers", default="SmoothGrad,GradientSHAP")
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "imagenet_reference")); a = ap.parse_args()
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
out = os.path.join(a.out, a.model); os.makedirs(out, exist_ok=True)
model = load_model(a.model, dev); X, ids, bg = load_images(a.n_img, dev, seed=23)
g = torch.Generator().manual_seed(29); Xp = X + a.sigma * torch.randn(X.shape, generator=g).to(dev)
with torch.no_grad():
    p0 = torch.cat([torch.softmax(model(X[i:i+4]), 1) for i in range(0, len(X), 4)])
    p1 = torch.cat([torch.softmax(model(Xp[i:i+4]), 1) for i in range(0, len(X), 4)])
t = p0.argmax(1); adm = P.admissible(p0, p1, t)[0].bool().cpu()
fl = lambda z: z.detach().flatten(1).cpu().double()
def dist(u, v): return P.eri_distance(u, v).item()
def rel(u, v): return ((u - v).norm() / u.norm().clamp_min(1e-12)).item()
for name in a.explainers.split(","):
    dest = os.path.join(out, f"{name}.csv")
    if os.path.exists(dest): print("SKIP", dest); continue
    t0 = time.time(); rows = []
    for i in range(len(X)):
        if not adm[i]: continue
        x, xp, ti = X[i:i+1], Xp[i:i+1], t[i:i+1]
        Er = Explainers(model, bg, seed=1000 + i, n_samples=a.n_ref, internal_bs=32)
        R = [fl(Er(name, x, ti)) for _ in range(4)]; S = [fl(Er(name, xp, ti)) for _ in range(4)]
        ptA, ptB = pair_terms(R[0], R[1], S[0], S[1]), pair_terms(R[2], R[3], S[2], S[3])
        Rm1, Rm2, Sm1, Sm2 = (R[0] + R[2]) / 2, (R[1] + R[3]) / 2, (S[0] + S[2]) / 2, (S[1] + S[3]) / 2
        ptF = pair_terms(Rm1, Rm2, Sm1, Sm2)
        ref = dict(ref_d=ptF["d_corr"].item(), refA_d=ptA["d_corr"].item(), refB_d=ptB["d_corr"].item(),
                   ref_R=(max(ptF["num"].item(), 0) / ptF["den"].item()) ** .5 if ptF["den"].item() > 0 else np.nan,
                   refA_R=(max(ptA["num"].item(), 0) / ptA["den"].item()) ** .5 if ptA["den"].item() > 0 else np.nan,
                   refB_R=(max(ptB["num"].item(), 0) / ptB["den"].item()) ** .5 if ptB["den"].item() > 0 else np.nan,
                   ref_sn=dist(Rm1, Rm2), ref_plain_d=dist((Rm1 + Rm2) / 2, (Sm1 + Sm2) / 2))
        for n in (4, 16):
            E = Explainers(model, bg, seed=5000 + 100 * i + n, n_samples=n, internal_bs=32)
            E2 = Explainers(model, bg, seed=7000 + 100 * i + n, n_samples=2 * n, internal_bs=32)
            for rep in range(a.reps):
                A1, A2, B1, B2 = [fl(E(name, z, ti)) for z in (x, x, xp, xp)]
                C, Dd = fl(E2(name, x, ti)), fl(E2(name, xp, ti))
                pt = pair_terms(A1, A2, B1, B2); N, M = pt["num"].item(), pt["den"].item()
                Ab, Bb = (A1 + A2) / 2, (B1 + B2) / 2
                rows.append(dict(model=a.model, explainer=name, image_id=int(ids[i]), n=n, rep=rep, **ref,
                    d_one=dist(A1, B1), d_one_2n=dist(C, Dd), d_avg=dist(Ab, Bb), d_corr=pt["d_corr"].item(),
                    rel_one=rel(A1, B1), rel_one_2n=rel(C, Dd), rel_avg=rel(Ab, Bb),
                    rel_corr=(max(N, 0) / M) ** .5 if M > 0 else np.nan, num=N, den=M, den2=pt["den2"].item(),
                    clipped=int(pt["d_corr_clipped"].item()), undefined=int(pt["d_corr_undefined"].item()),
                    sn=dist(A1, A2)))
        print(f"{a.model}/{name} image {i} done {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(dest + ".tmp", index=False); os.replace(dest + ".tmp", dest)
    print(f"FINISHED {a.model}/{name} {len(rows)} rows {time.time()-t0:.0f}s", flush=True)
print("REFERENCE_DONE", a.model, flush=True)
