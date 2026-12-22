"""Independent-outcome test on real ImageNetV2 models (no planted features).

Model-only evidence map: occlusion over a 7x7 grid (32-px cells). For cell k, r_k(z) = max(0, logit_t(z) -
logit_t(z with cell k replaced by its blurred version)); e(z) = r / sum(r) (undefined if sum r < 0.05).
Pairs with fresh pixel noise sigma (prediction must be kept, as usual):
  remove-top   x' = x with the most important cell blurred (alpha 1 or 0.5)     (evidence tends to move)
  remove-low   x' = x with the least important cell blurred              (similar edit, evidence tends to stay)
Outcome: total-variation distance TV(e(x), e(x')) >= tau (default 0.25), computed from the model alone.
Scores per pair at equal compute (two calls per input): d, d_corr, rel, raw, input_change (placebo).

Usage: PYTHONPATH=. python scripts/eval_imagenet_evidence.py --model resnet50 [--n 150]
"""
import argparse, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torchvision.transforms.functional as TF

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='resnet50'); ap.add_argument('--n', type=int, default=150)
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--sigma', type=float, default=0.02); ap.add_argument('--grid', type=int, default=7)
ap.add_argument('--n-samples', type=int, default=16); ap.add_argument('--ig-steps', type=int, default=16)
ap.add_argument('--internal-bs', type=int, default=16)
ap.add_argument('--explainers', default='Saliency,GradxInput,IG,SmoothGrad,GradientSHAP')
ap.add_argument('--out', default='results/evidence_imagenet')
a = ap.parse_args()
from eribench.imagenet import load_model, load_images
from eribench.explainers import Explainers
from eribench import protocol as P
from eribench.noisecorr import pair_terms

dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = load_model(a.model, dev); X, ids, bg = load_images(a.n, dev, seed=a.seed)
root = Path(a.out) / a.model / f'seed{a.seed}'; root.mkdir(parents=True, exist_ok=True)
H = X.shape[-1]; c = H // a.grid
XB = torch.stack([TF.gaussian_blur(x, 31, 10.0) for x in X])          # blurred reference


def cellmask(k):
    m = torch.zeros(1, H, H, device=dev); i, j = divmod(k, a.grid); m[:, i*c:(i+1)*c, j*c:(j+1)*c] = 1; return m


MASKS = torch.stack([cellmask(k) for k in range(a.grid ** 2)])        # K,1,H,H


def evidence(z, zb, t):
    with torch.no_grad():
        l = model(z).gather(1, t[:, None]).squeeze(1)
        r = []
        for k in range(len(MASKS)):
            zk = torch.where(MASKS[k].bool(), zb, z)
            r.append((l - model(zk).gather(1, t[:, None]).squeeze(1)).clamp_min(0))
        r = torch.stack(r, 1); s = r.sum(1, keepdim=True)
    return torch.where(s >= .05, r / s.clamp_min(1e-9), torch.full_like(r, float('nan'))).cpu()


# ---- pairs shared by all explainers
g = torch.Generator().manual_seed(4400 + a.seed); PAIRS = []
for j in range(0, a.n, a.bs):
    x, xb = X[j:j+a.bs], XB[j:j+a.bs]
    with torch.no_grad(): pp = torch.softmax(model(x), 1); t = pp.argmax(1)
    e0 = evidence(x, xb, t)
    x0 = (x + a.sigma * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1)
    e0n = evidence(x0, xb, t)
    for kind, alpha in [('remove-top', 1.0), ('remove-top', 0.5), ('remove-low', 1.0), ('remove-low', 0.5)]:
        ks = (torch.nan_to_num(e0, nan=0).argmax(1) if kind == 'remove-top' else torch.nan_to_num(e0, nan=9).argmin(1))
        m = MASKS[ks.to(dev)] * alpha
        xp = (m * xb + (1 - m) * x + a.sigma * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1)
        with torch.no_grad(): qp = torch.softmax(model(xp), 1)
        adm, dp, js = P.admissible(pp, qp, t)
        e1 = evidence(xp, xb, t)
        tv = 0.5 * (e0n - e1).abs().sum(1)
        PAIRS.append(dict(j=j, kind=kind, alpha=alpha, x0=x0, xp=xp, t=t, adm=adm.cpu(), tv=tv, inch=(xp - x0).flatten(1).norm(dim=1).cpu()))
print(f'{a.model}: {len(PAIRS)} pair batches built', flush=True)

for name in a.explainers.split(','):
    dest = root / f'{name}.csv'
    if dest.exists(): print('SKIP', dest, flush=True); continue
    t0 = time.time(); rows = []
    E = Explainers(model, bg, seed=a.seed, n_samples=a.n_samples, ig_steps=a.ig_steps, internal_bs=a.internal_bs)
    for q in PAIRS:
        A1, A2 = E(name, q['x0'], q['t']), E(name, q['x0'], q['t'])
        B1, B2 = E(name, q['xp'], q['t']), E(name, q['xp'], q['t'])
        pt = {k: v.detach().cpu() for k, v in pair_terms(A1, A2, B1, B2).items()}
        dd = P.eri_distance(A1, B1).detach().cpu(); raw = P.raw_distance(A1, B1).detach().cpu()
        nrm = A1.flatten(1).norm(dim=1).detach().cpu().clamp_min(1e-12)
        Ab, Bb = (A1 + A2) / 2, (B1 + B2) / 2           # two-call average (equal-compute baseline)
        da = P.eri_distance(Ab, Bb).detach().cpu()
        ra = ((Ab - Bb).flatten(1).norm(dim=1) / Ab.flatten(1).norm(dim=1).clamp_min(1e-12)).detach().cpu()
        for i in range(len(q['t'])):
            rows.append(dict(model=a.model, explainer=name, seed=a.seed, image_id=int(ids[q['j'] + i]), kind=q['kind'], alpha=q['alpha'],
                             admissible=int(q['adm'][i]), tv=float(q['tv'][i]), input_change=float(q['inch'][i]),
                             d=float(dd[i]), d_corr=float(pt['d_corr'][i]), d_corr_undefined=int(pt['d_corr_undefined'][i]),
                             d_corr_clipped=int(pt['d_corr_clipped'][i]), raw=float(raw[i]), rel=float(raw[i] / nrm[i]),
                             sn_d=float(P.eri_distance(A1[i:i+1], A2[i:i+1])),
                             d_avg=float(da[i]), rel_avg=float(ra[i]), num=float(pt['num'][i]), den=float(pt['den'][i]),
                             den2=float(pt['den2'][i]), cross=float(pt['cross'][i])))
    df = pd.DataFrame(rows); df.to_csv(dest.with_suffix('.tmp'), index=False); os.replace(dest.with_suffix('.tmp'), dest)
    print(f'FINISHED {a.model}/{name} {len(df)} pairs {time.time()-t0:.0f}s', flush=True)
print('EVIDENCE_DONE', a.model, flush=True)
