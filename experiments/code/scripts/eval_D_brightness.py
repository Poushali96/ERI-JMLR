"""ERI-D validation (ANALYSIS_PLAN_D_validation.md). CIFAR-10 epoch-30 models, untouched test images."""
import os, sys, numpy as np, pandas as pd, torch, torchvision.transforms.functional as TF
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench import protocol as P
from eribench.noisecorr import pair_terms
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
data = load_cifar10(dev); OUT = 'results/D_brightness'; os.makedirs(OUT, exist_ok=True)
test_idx = np.random.RandomState(777).permutation(10000)[1300:1600]
bg = data["x_train"][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64], device=dev)]
def gauss(s): return lambda x, g: (x + s * torch.randn(x.shape, generator=g).to(x.device)).clamp(0, 1)
def sp(fr):
    def f(x, g):
        u = torch.rand((x.shape[0], 1, 32, 32), generator=g).to(x.device).expand_as(x)
        return torch.where(u < fr / 2, torch.zeros_like(x), torch.where(u > 1 - fr / 2, torch.ones_like(x), x))
    return f
def occ(x, g): x = x.clone(); x[:, :, 12:20, 12:20] = 0.5; return x
SH = [("gaussian", gauss(0.04)), ("brightness", lambda x, g: (x + 0.15).clamp(0, 1)),
      ("contrast", lambda x, g: ((x - x.mean((1, 2, 3), keepdim=True)) * 0.7 + x.mean((1, 2, 3), keepdim=True)).clamp(0, 1)),
      ("blur", lambda x, g: TF.gaussian_blur(x, [3, 3], [0.8, 0.8])), ("occlusion", occ), ("salt_pepper", sp(0.02))]
@torch.no_grad()
def evidence(model, x, t, fill='gray'):
    base = model(x).gather(1, t[:, None]).squeeze(1); prof = []; mu = x.mean((2, 3), keepdim=True)
    for i in range(4):
        for j in range(4):
            z = x.clone(); z[:, :, 8*i:8*i+8, 8*j:8*j+8] = 0.5 if fill == 'gray' else mu.expand(-1, -1, 8, 8)
            prof.append(base - model(z).gather(1, t[:, None]).squeeze(1))
    p = torch.stack(prof, 1).clamp_min(0); return p / p.sum(1, keepdim=True).clamp_min(1e-12)
rows = []
for seed in range(3):
    model = load_for_attribution(os.path.expanduser(f"~/eri-runs/cifar/seed{seed}/ckpt/epoch030.pt"), dev)
    X = data["x_test"][torch.as_tensor(test_idx, device=dev)]
    with torch.no_grad(): p0 = torch.softmax(model(X), 1)
    t = p0.argmax(1); ev0 = evidence(model, X, t); ev0m = evidence(model, X, t, 'mean')
    E = {k: Explainers(model, bg, seed=1000 * seed + k, n_samples=16) for k in (1, 2, 3, 4)}
    G0 = {nm: torch.cat([E[1](nm, X[b:b+50], t[b:b+50]).detach().float().cpu() for b in range(0, 300, 50)]) for nm in ["Saliency", "IG", "GradxInput", "SmoothGrad"]}
    G0b = torch.cat([E[2]("SmoothGrad", X[b:b+50], t[b:b+50]).detach().float().cpu() for b in range(0, 300, 50)])
    for k, (sh, fn) in [(i, x) for i, x in enumerate(SH) if x[0] in ('brightness', 'gaussian')]:
        g = torch.Generator().manual_seed(5000 + 10 * seed + k); Xp = fn(X, g)
        with torch.no_grad(): p1 = torch.softmax(model(Xp), 1)
        adm, conf, js = P.admissible(p0, p1, t); ev1 = evidence(model, Xp, t); ev1m = evidence(model, Xp, t, 'mean')
        tv = 0.5 * (ev0 - ev1).abs().sum(1).cpu(); dx = (Xp - X).flatten(1).norm(dim=1).cpu()
        r = dict(ev_tv_mean=(0.5 * (ev0m - ev1m).abs().sum(1)).cpu().numpy(), seed=seed, shift=sh, img=test_idx, adm=adm.cpu().numpy(), ev_tv=tv.numpy(), dx=dx.numpy(), pred_change=(p1.argmax(1) != t).cpu().numpy())
        for nm in ["Saliency", "IG", "GradxInput"]:
            G1 = torch.cat([E[3](nm, Xp[b:b+50], t[b:b+50]).detach().float().cpu() for b in range(0, 300, 50)])
            a, b_ = G0[nm].flatten(1), G1.flatten(1)
            r[f'd_{nm}'] = P.eri_distance(a, b_).numpy(); r[f'raw_{nm}'] = (a - b_).norm(dim=1).numpy(); r[f'rel_{nm}'] = r[f'raw_{nm}'] / a.norm(dim=1).clamp_min(1e-12).numpy()
            if nm == "SmoothGrad":
                G1b = torch.cat([E[4](nm, Xp[b:b+50], t[b:b+50]).detach().float().cpu() for b in range(0, 300, 50)])
                pt = pair_terms(G0[nm].double(), G0b.double(), G1.double(), G1b.double())
                r['davg_SmoothGrad'] = P.eri_distance((G0[nm] + G0b).flatten(1), (G1 + G1b).flatten(1)).numpy()
                r['dcorr_SmoothGrad'] = pt['d_corr'].numpy(); r['clip_SmoothGrad'] = pt['d_corr_clipped'].numpy(); r['undef_SmoothGrad'] = pt['d_corr_undefined'].numpy()
                r['sn_SmoothGrad'] = P.eri_distance(G0[nm].flatten(1), G0b.flatten(1)).numpy()
        rows.append(pd.DataFrame(r)); print(seed, sh, 'cov', round(float(adm.float().mean()), 3), flush=True)
pd.concat(rows).to_csv(f'{OUT}/raw.csv', index=False); print('DB_DONE')
