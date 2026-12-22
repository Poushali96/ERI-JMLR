"""ERI-T controlled validation (ANALYSIS_PLAN_T_validation.md). CPU."""
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench import protocol as P
from eribench.noisecorr import pair_terms
from captum.attr import Saliency, IntegratedGradients, InputXGradient, NoiseTunnel
OUT = 'results/T_validation'; os.makedirs(OUT, exist_ok=True); L = 32; tt = torch.arange(L) / L
wave = torch.sin(2 * np.pi * 3 * tt)
def window(cls, grp, amp, g, extra=0.0):
    x = 0.5 * torch.randn(5, L, generator=g); x[4] = 0
    s = (1 if cls else -1) * amp * wave; ch = [0, 1] if grp == 'A' else [2, 3]; x[ch] += s
    if extra: x[4] += extra * torch.randn(L, generator=g)
    return x
def net():
    return torch.nn.Sequential(torch.nn.Conv1d(5, 16, 5, padding=2), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool1d(1), torch.nn.Flatten(), torch.nn.Linear(16, 2))
def explain(m, nm, x, t, seed):
    torch.manual_seed(seed); x = x.clone().requires_grad_(True)
    if nm == 'Saliency': return Saliency(m).attribute(x, target=t, abs=False).detach()
    if nm == 'IG': return IntegratedGradients(m).attribute(x, target=t, baselines=torch.zeros_like(x), n_steps=32).detach()
    if nm == 'GradxInput': return InputXGradient(m).attribute(x, target=t).detach()
    if nm == 'SmoothGrad': return NoiseTunnel(Saliency(m)).attribute(x, nt_type='smoothgrad', nt_samples=16, stdevs=0.3, target=t, abs=False).detach()
    if nm == 'Random': return torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    if nm == 'Constant': return torch.ones_like(x)
@torch.no_grad()
def share(m, x, t):
    b = m(x).gather(1, t[:, None]).squeeze(1); r = {}
    for k, ch in (('A', [0, 1]), ('B', [2, 3])):
        z = x.clone(); z[:, ch] = 0; r[k] = b - m(z).gather(1, t[:, None]).squeeze(1)
    return r['A'] / (r['A'].abs() + r['B'].abs()).clamp_min(1e-9)
rows = []
for seed in range(5):
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed)
    Xtr = torch.stack([window(c, gp, 1.0, g) for c, gp in zip(torch.randint(0, 2, (8000,), generator=g).tolist(), np.where(torch.rand(8000, generator=g).numpy() < .5, 'A', 'B'))])
    ytr = torch.tensor([1 if w[[0, 1, 2, 3]].mul(wave).sum() > 0 else 0 for w in Xtr])
    m = net(); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for ep in range(15):
        perm = torch.randperm(8000, generator=g)
        for i in range(0, 8000, 128):
            b = perm[i:i+128]; opt.zero_grad(); torch.nn.functional.cross_entropy(m(Xtr[b]), ytr[b]).backward(); opt.step()
    m.eval()
    # event transitions 9->10 for 3 sequence types, 200 each; stable amplitude chosen to match input change
    xa, xb, typ, seq = [], [], [], []
    for k, ty in enumerate(['switch', 'stable', 'sham']):
        for j in range(200):
            c = int(torch.randint(0, 2, (1,), generator=g)); w9 = window(c, 'A', 1.0, g)
            if ty == 'switch': w10 = window(c, 'B', 1.0, g)
            elif ty == 'stable': w10 = window(c, 'A', 1.0 + float(torch.empty(1).uniform_(1.0, 3.0, generator=g)) * (1 if torch.rand(1, generator=g) < .5 else -1) * 0 + float(torch.empty(1).uniform_(-0.6, 2.6, generator=g)), g) if False else window(c, 'A', float(torch.empty(1).uniform_(0.0, 3.0, generator=g)), g)
            else: w10 = window(c, 'A', 1.0, g, extra=float(torch.empty(1).uniform_(0.5, 2.0, generator=g)))
            xa.append(w9); xb.append(w10); typ.append(ty); seq.append(k * 1000 + j)
    xa, xb = torch.stack(xa), torch.stack(xb)
    with torch.no_grad(): pa, pb = torch.softmax(m(xa), 1), torch.softmax(m(xb), 1)
    t = pa.argmax(1); adm, _, _ = P.admissible(pa, pb, t); compat = (pb.argmax(1) == t)
    r = dict(seed=seed, seq=seq, type=typ, compat=compat.numpy(), adm=adm.numpy(), dx=(xb - xa).flatten(1).norm(dim=1).numpy(), ev=(share(m, xa, t) - share(m, xb, t)).abs().numpy())
    for nm in ['Saliency', 'IG', 'GradxInput', 'SmoothGrad', 'Random', 'Constant']:
        s0 = 100 * seed + len(nm)
        a1, b1 = explain(m, nm, xa, t, s0 + 1).flatten(1), explain(m, nm, xb, t, s0 + 2).flatten(1)
        r[f'd_{nm}'] = P.eri_distance(a1, b1).numpy()
        if nm == 'SmoothGrad':
            a2, b2 = explain(m, nm, xa, t, s0 + 3).flatten(1), explain(m, nm, xb, t, s0 + 4).flatten(1)
            pt = pair_terms(a1.double(), a2.double(), b1.double(), b2.double())
            r['davg_SmoothGrad'] = P.eri_distance(a1 + a2, b1 + b2).numpy(); r['dcorr_SmoothGrad'] = pt['d_corr'].numpy(); r['clip_SmoothGrad'] = pt['d_corr_clipped'].numpy(); r['sn_SmoothGrad'] = P.eri_distance(a1, a2).numpy()
    rows.append(pd.DataFrame(r)); print(seed, 'compat', compat.float().mean().item(), 'adm', adm.float().mean().item(), flush=True)
pd.concat(rows).to_csv(f'{OUT}/raw.csv', index=False); print('T_DONE')
