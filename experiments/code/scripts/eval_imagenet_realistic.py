"""Realistic perturbations on ImageNetV2, matched pairs (same x' for every explainer).

Perturbation families (severity drawn uniformly per draw, mild, intended to keep the prediction):
  brightness  x * U(0.85, 1.15)
  contrast    mean + (x - mean) * U(0.8, 1.2)
  blur        Gaussian blur, sigma U(0.5, 1.2), kernel 5
  jpeg        JPEG quality U{60..90}
  shift       circular translation by U{-8..8} px in each axis
Per pair: raw, norm_relative, eri_directional (one call each) and, for stochastic
explainers, the corrected ERI distance from two calls per input (eribench.noisecorr).

Usage: PYTHONPATH=. python scripts/eval_imagenet_realistic.py --model resnet50 --family blur
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import torchvision.transforms.functional as TF
from torchvision.io import encode_jpeg, decode_jpeg

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='resnet50'); ap.add_argument('--family', required=True)
ap.add_argument('--n', type=int, default=100); ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--bs', type=int, default=4); ap.add_argument('--draws', type=int, default=2)
ap.add_argument('--n-samples', type=int, default=16); ap.add_argument('--ig-steps', type=int, default=16)
ap.add_argument('--internal-bs', type=int, default=16)
ap.add_argument('--explainers', default='Saliency,GradxInput,IG,SmoothGrad,GradientSHAP')
ap.add_argument('--out', default='results/realistic')
a = ap.parse_args()
from eribench.imagenet import load_model, load_images, labels
from eribench.explainers import Explainers
from eribench import protocol as P
from eribench.noisecorr import pair_terms

dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
model = load_model(a.model, dev); X, ids, bg = load_images(a.n, dev, seed=a.seed); y = labels(ids)
root = Path(a.out) / a.model / f'seed{a.seed}' / a.family; root.mkdir(parents=True, exist_ok=True)
(root / 'manifest.json').write_text(json.dumps(vars(a), indent=2))


def perturb(x, rng):
    f = a.family
    if f == 'brightness':
        return (x * torch.tensor(rng.uniform(.85, 1.15, (len(x), 1, 1, 1)), dtype=x.dtype, device=x.device)).clamp(0, 1)
    if f == 'contrast':
        m = x.mean((1, 2, 3), keepdim=True); s = torch.tensor(rng.uniform(.8, 1.2, (len(x), 1, 1, 1)), dtype=x.dtype, device=x.device)
        return (m + (x - m) * s).clamp(0, 1)
    if f == 'blur':
        return torch.stack([TF.gaussian_blur(xi, 5, float(rng.uniform(.5, 1.2))) for xi in x])
    if f == 'jpeg':
        out = []
        for xi in x:
            u8 = (xi.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
            out.append(decode_jpeg(encode_jpeg(u8, quality=int(rng.integers(60, 91)))).float().div(255))
        return torch.stack(out).to(x.device)
    if f == 'shift':
        return torch.stack([torch.roll(xi, (int(rng.integers(-8, 9)), int(rng.integers(-8, 9))), (1, 2)) for xi in x])
    raise ValueError(f)


for name in a.explainers.split(','):
    dest = root / f'{name}.csv'
    if dest.exists(): print('SKIP', dest, flush=True); continue
    t0 = time.time(); rows = []
    E = Explainers(model, bg, seed=a.seed, n_samples=a.n_samples, ig_steps=a.ig_steps, internal_bs=a.internal_bs)
    stoch = name in E.stochastic
    rng = np.random.default_rng(a.seed * 31 + 7)          # same x' for every explainer
    for j in range(0, a.n, a.bs):
        x = X[j:j + a.bs]
        with torch.no_grad(): pp = torch.softmax(model(x), 1); t = pp.argmax(1)
        A1 = E(name, x, t); A2 = E(name, x, t) if stoch else A1
        nrm = A1.flatten(1).norm(dim=1).detach().cpu()
        for r in range(a.draws):
            xs = perturb(x, rng)
            with torch.no_grad(): qp = torch.softmax(model(xs), 1)
            adm, dp, js = P.admissible(pp, qp, t)
            B1 = E(name, xs, t); B2 = E(name, xs, t) if stoch else B1
            raw = P.raw_distance(A1, B1).detach().cpu(); dd = P.eri_distance(A1, B1).detach().cpu()
            pt = {k: v.detach().cpu() for k, v in pair_terms(A1, A2, B1, B2).items()} if stoch else None
            for i in range(len(x)):
                rows.append(dict(model=a.model, family=a.family, explainer=name, seed=a.seed, image_id=int(ids[j + i]), draw=r,
                                 correct=int(t[i] == y[j + i]), same_class=int(qp[i].argmax() == t[i]), admissible=int(adm[i]),
                                 conf_change=float(dp[i]), js_nats=float(js[i]), input_change=float((xs[i] - x[i]).norm()),
                                 raw=float(raw[i]), norm_relative=float(raw[i] / nrm[i].clamp_min(1e-12)), eri_directional=float(dd[i]),
                                 attr_norm=float(nrm[i]),
                                 d_corr=float(pt['d_corr'][i]) if stoch else float(dd[i]),
                                 num=float(pt['num'][i]) if stoch else float(raw[i] ** 2),
                                 den=float(pt['den'][i]) if stoch else float(nrm[i] ** 2),
                                 sn_d=float(P.eri_distance(A1[i:i+1], A2[i:i+1])) if stoch else 0.0))
    df = pd.DataFrame(rows); df.to_csv(dest.with_suffix('.tmp'), index=False); os.replace(dest.with_suffix('.tmp'), dest)
    print(f'FINISHED {a.model}/{a.family}/{name} {len(df)} pairs, {df.admissible.mean():.2f} adm, {time.time()-t0:.0f}s', flush=True)
print('REALISTIC_DONE', a.model, a.family, flush=True)
