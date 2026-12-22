"""Prospective SNR test, setting S1 (ViT-B/16). Usage: --stage dev|calib|final"""
import os, sys, json, time, argparse, subprocess, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench.imagenet import load_model, _files, _load
from eribench.explainers import Explainers
from eribench import protocol as P
from eribench.noisecorr import pair_terms
ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); a = ap.parse_args()
dev = torch.device('mps'); OUT = 'results/prospective_snr'; os.makedirs(OUT, exist_ok=True)
files = _files(); used = set()
for s in range(10): used |= set(np.random.RandomState(1000 + s).permutation(len(files))[:416].tolist())
cand = [i for i in np.random.RandomState(31337).permutation(len(files)) if i not in used]
SETS = {'dev': cand[:2], 'calib': cand[2:14], 'final': cand[14:62]}; BG = cand[62:78]
model = load_model('vit_b_16', dev); bg = torch.stack([_load(files[i][0]) for i in BG]).to(dev)
BUD = {'dev': [4], 'calib': [8], 'final': [4, 32]}[a.stage]; REF = 256
EXP = ['Saliency', 'IG', 'SmoothGrad', 'GradientSHAP']; rows = []; t0 = time.time()
for k, idx in enumerate(SETS[a.stage]):
    x = _load(files[idx][0])[None].to(dev)
    g = torch.Generator().manual_seed(int(idx)); xp = x + 0.03 * torch.randn(x.shape, generator=g).to(dev)
    with torch.no_grad(): p0, p1 = torch.softmax(model(x), 1), torch.softmax(model(xp), 1)
    t = p0.argmax(1); adm = bool(P.admissible(p0, p1, t)[0].item())
    for e in EXP:
        for n in (BUD + [REF]) if e in ('SmoothGrad', 'GradientSHAP') else [0]:
            calls = []
            for c in range(4):     # A1, A2 at x; B1, B2 at x'
                torch.manual_seed(int(idx) * 100 + (n % 997) * 7 + c * 1000003 % 99991)
                E = Explainers(model, bg, seed=int(idx) * 10 + c, n_samples=max(n, 1), ig_steps=32, internal_bs=8)
                calls.append(E(e, x if c < 2 else xp, t).detach().cpu().double().flatten(1))
            A1, A2, B1, B2 = calls; pt = pair_terms(A1, A2, B1, B2)
            rows.append(dict(img=int(idx), expl=e, n=n, adm=adm, num=pt['num'].item(), den=pt['den'].item(), den2=pt['den2'].item(), cross=pt['cross'].item(),
                             sx=((A1 - A2) ** 2).sum().item(), sxp=((B1 - B2) ** 2).sum().item(), nA1=A1.norm().item(),
                             d=P.eri_distance(A1, B1).item(), d_avg=P.eri_distance(A1 + A2, B1 + B2).item(), d_corr=pt['d_corr'].item(),
                             clip=pt['d_corr_clipped'].item(), undef=pt['d_corr_undefined'].item(),
                             d_selfA=P.eri_distance(A1, A2).item()))
    print(a.stage, k + 1, len(SETS[a.stage]), round(time.time() - t0), 's', flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/vit_{a.stage}.csv', index=False); print('STAGE_DONE', a.stage)
