"""ERI-R trained-model validation (ANALYSIS_PLAN_R_validation.md). CPU."""
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench import protocol as P
from captum.attr import Saliency, IntegratedGradients, InputXGradient
torch.set_default_dtype(torch.float64); OUT = 'results/R_validation'; os.makedirs(OUT, exist_ok=True)
def data(n, g):
    u = torch.randn(n, 10, generator=g); x = u.clone(); x[:, 1] = u[:, 0]; y = ((u[:, 0] + u[:, 2]) > 0).long(); return x, y
def explain(m, nm, x, t, seed):
    x = x.clone().requires_grad_(True)
    if nm == 'Saliency': return Saliency(m).attribute(x, target=t, abs=False).detach()
    if nm == 'IG': return IntegratedGradients(m).attribute(x, target=t, baselines=torch.zeros_like(x), n_steps=32).detach()
    if nm == 'GradxInput': return InputXGradient(m).attribute(x, target=t).detach()
    if nm == 'Random': return torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    if nm == 'Constant': return torch.ones_like(x) * torch.linspace(1, 2, 10)
def proj(a): a = a.clone(); a[:, 0] = a[:, 0] + a[:, 1]; a[:, 1] = 0; return a
@torch.no_grad()
def reliance(m, x, t):
    b = m(x).gather(1, t[:, None]).squeeze(1); z = x.clone(); z[:, [0, 1]] = 0; rg = b - m(z).gather(1, t[:, None]).squeeze(1)
    z = x.clone(); z[:, 2] = 0; r2 = b - m(z).gather(1, t[:, None]).squeeze(1); return rg / (rg.abs() + r2.abs()).clamp_min(1e-12)
rows = []
for seed in range(5):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    m = torch.nn.Sequential(torch.nn.Linear(10, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
    X, Y = data(20000, g); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(30):
        perm = torch.randperm(20000, generator=g)
        for i in range(0, 20000, 128):
            b = perm[i:i+128]; xb = X[b].clone(); drop = torch.rand(len(b), 3, generator=g) < 0.3
            xb[:, [0, 1, 2]] = xb[:, [0, 1, 2]] * (~drop)
            opt.zero_grad(); torch.nn.functional.cross_entropy(m(xb), Y[b]).backward(); opt.step()
    m.eval(); Xe, Ye = data(2000, g)
    xW = Xe.clone(); xW[:, 1] = 0; xX = Xe.clone(); xX[:, [0, 1]] = 0
    with torch.no_grad(): p1, pW, pX = [torch.softmax(m(z), 1) for z in (Xe, xW, xX)]
    t = p1.argmax(1); s1, sW, sX = reliance(m, Xe, t), reliance(m, xW, t), reliance(m, xX, t)
    r = dict(seed=seed, i=np.arange(2000), acc=float((t == Ye).double().mean()), compatW=(pW.argmax(1) == t).numpy(), compatX=(pX.argmax(1) == t).numpy(),
             admW=P.admissible(p1, pW, t)[0].numpy(), admX=P.admissible(p1, pX, t)[0].numpy(), dxW=(xW - Xe).norm(dim=1).numpy(), dxX=(xX - Xe).norm(dim=1).numpy(),
             groupshare_ref=s1.numpy(), groupshare_W=sW.numpy(), groupshare_X=sX.numpy())
    for nm in ['Saliency', 'IG', 'GradxInput', 'Random', 'Constant']:
        a1 = explain(m, nm, Xe, t, 10 * seed + 1); aW = explain(m, nm, xW, t, 10 * seed + 2); aX = explain(m, nm, xX, t, 10 * seed + 3)
        for c, a in (('W', aW), ('X', aX)):
            r[f'du_{c}_{nm}'] = P.eri_distance(a1, a).numpy(); r[f'dp_{c}_{nm}'] = P.eri_distance(proj(a1), proj(a)).numpy()
        r[f'within_share_ref_{nm}'] = (a1[:, 0] / (a1[:, 0].abs() + a1[:, 1].abs()).clamp_min(1e-12)).numpy(); r[f'within_share_W_{nm}'] = (aW[:, 0] / (aW[:, 0].abs() + aW[:, 1].abs()).clamp_min(1e-12)).numpy()
    rows.append(pd.DataFrame(r)); print(seed, 'acc', round(r['acc'], 3), 'compat W/X', r['compatW'].mean().round(3), r['compatX'].mean().round(3), 'groupshare ref/W/X', s1.mean().item().__round__(3), sW.mean().item().__round__(3), sX.mean().item().__round__(3), flush=True)
pd.concat(rows).to_csv(f'{OUT}/raw.csv', index=False); print('R_DONE')
