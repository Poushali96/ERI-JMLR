"""ERI-M controlled validation (ANALYSIS_PLAN_M_validation.md). CPU."""
import os, sys, copy, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench import protocol as P
from eribench.noisecorr import pair_terms
from captum.attr import Saliency, IntegratedGradients, InputXGradient, NoiseTunnel
torch.set_default_dtype(torch.float64); OUT = 'results/M_validation'; os.makedirs(OUT, exist_ok=True)
A, Bg = list(range(0, 4)), list(range(4, 8))
def data(n, g, drop=None):
    x = torch.randn(n, 12, generator=g); y = ((x[:, A].sum(1) + x[:, Bg].sum(1)) > 0).long()
    if drop is not None:
        m = torch.rand(n, generator=g) < 0.9; x[m][:, drop] = 0; xx = x.clone(); xx[m.nonzero().squeeze(1)[:, None], torch.tensor(drop)] = torch.randn(int(m.sum()), len(drop), generator=g); x = xx
    return x, y
def mlp(): return torch.nn.Sequential(torch.nn.Linear(12, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
def fit(m, x, y, ep, g):
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(ep):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), 128):
            b = perm[i:i+128]; opt.zero_grad(); torch.nn.functional.cross_entropy(m(x[b]), y[b]).backward(); opt.step()
    return m.eval()
def permute(m, g):
    m2 = copy.deepcopy(m); p1 = torch.randperm(64, generator=g); p2 = torch.randperm(64, generator=g)
    L = [m2[0], m2[2], m2[4]]
    with torch.no_grad():
        L[0].weight.copy_(L[0].weight[p1]); L[0].bias.copy_(L[0].bias[p1])
        L[1].weight.copy_(L[1].weight[p2][:, p1]); L[1].bias.copy_(L[1].bias[p2]); L[2].weight.copy_(L[2].weight[:, p2])
    return m2
def explain(m, nm, x, t, seed):
    torch.manual_seed(seed); x = x.clone().requires_grad_(True)
    if nm == 'Saliency': return Saliency(m).attribute(x, target=t, abs=False).detach()
    if nm == 'IG': return IntegratedGradients(m).attribute(x, target=t, baselines=torch.zeros_like(x), n_steps=32).detach()
    if nm == 'GradxInput': return InputXGradient(m).attribute(x, target=t).detach()
    if nm == 'SmoothGrad': return NoiseTunnel(Saliency(m)).attribute(x, nt_type='smoothgrad', nt_samples=16, stdevs=0.3, target=t, abs=False).detach()
    if nm == 'Random': return torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    if nm == 'Constant': return torch.ones_like(x) * torch.linspace(1, 2, 12)
@torch.no_grad()
def share(m, x, t):
    base = m(x).gather(1, t[:, None]).squeeze(1); r = {}
    for nm, G in (('A', A), ('B', Bg)):
        z = x.clone(); z[:, G] = 0; r[nm] = base - m(z).gather(1, t[:, None]).squeeze(1)
    return r['A'] / (r['A'].abs() + r['B'].abs()).clamp_min(1e-12)
rows = []
for seed in range(5):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    xa, ya = data(20000, g, drop=Bg); mA = fit(mlp(), xa, ya, 30, g)
    mB = permute(mA, g); mC = copy.deepcopy(mA); xc, yc = data(20000, g, drop=A); mC = fit(mC.train(), xc, yc, 30, g)
    X, Y = data(2000, g)
    with torch.no_grad(): pA, pB, pC = [torch.softmax(m(X), 1) for m in (mA, mB, mC)]
    t = pA.argmax(1); fdiff = (mA(X) - mB(X)).abs().max().item()
    compat = (pC.argmax(1) == t).numpy(); adm = P.admissible(pA, pC, t)[0].numpy()
    sA, sC = share(mA, X, t), share(mC, X, t)
    base = dict(seed=seed, i=np.arange(2000), compat=compat, adm=adm, ev_change=(sA - sC).abs().numpy(), sA=sA.numpy(), sC=sC.numpy(),
                accA=float((pA.argmax(1) == Y).double().mean()), accC=float((pC.argmax(1) == Y).double().mean()), perm_maxdiff=fdiff)
    r = dict(base)
    for nm in ['Saliency', 'IG', 'GradxInput', 'SmoothGrad', 'Random', 'Constant']:
        k = 100 * seed + 10 * len(nm)
        a1, a2 = explain(mA, nm, X, t, k + 1), explain(mA, nm, X, t, k + 2)
        b1 = explain(mB, nm, X, t, k + 3); c1, c2 = explain(mC, nm, X, t, k + 4), explain(mC, nm, X, t, k + 5)
        r[f'dAA_{nm}'] = P.eri_distance(a1, a2).numpy(); r[f'dAB_{nm}'] = P.eri_distance(a1, b1).numpy(); r[f'dAC_{nm}'] = P.eri_distance(a1, c1).numpy()
        if nm == 'SmoothGrad':
            pt = pair_terms(a1, a2, c1, c2); r['dAC_avg_SmoothGrad'] = P.eri_distance(a1 + a2, c1 + c2).numpy()
            r['dAC_corr_SmoothGrad'] = pt['d_corr'].numpy(); r['clip_SmoothGrad'] = pt['d_corr_clipped'].numpy()
    rows.append(pd.DataFrame(r)); print(seed, 'accA', round(base['accA'], 3), 'accC', round(base['accC'], 3), 'perm maxdiff', fdiff, 'compat', compat.mean().round(3), 'adm', adm.mean().round(3), flush=True)
pd.concat(rows).to_csv(f'{OUT}/raw.csv', index=False); print('M_DONE')
