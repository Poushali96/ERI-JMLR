"""Independent benchmark replication (ANALYSIS_PLAN_quantus.md). CPU."""
import os, sys, json, time, numpy as np, pandas as pd, torch, torchvision
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench.noisecorr import pair_terms
from eribench import protocol as P
from quantus.helpers.model.models import LeNet
from captum.attr import Saliency, IntegratedGradients, InputXGradient, GradientShap, NoiseTunnel
torch.set_num_threads(8); OUT = 'results/quantus_bench_v2'; os.makedirs(OUT, exist_ok=True)
tr = torchvision.datasets.MNIST('data_mnist', train=True); te = torchvision.datasets.MNIST('data_mnist', train=False)
Xtr = tr.data.float()[:, None] / 255; Ytr = tr.targets; Xte = te.data.float()[:, None] / 255; Yte = te.targets
EXP = ['Saliency', 'IG', 'InputXGradient', 'GradientShap', 'SmoothGrad']; STO = {'GradientShap', 'SmoothGrad'}
def train(seed):
    torch.manual_seed(seed); m = LeNet(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(3):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            b = perm[i:i+128]; opt.zero_grad(); torch.nn.functional.cross_entropy(m(Xtr[b]), Ytr[b]).backward(); opt.step()
    m.eval(); acc = (m(Xte).argmax(1) == Yte).float().mean().item(); return m, acc
def explain(m, name, x, t, n, seed):
    torch.manual_seed(seed); x = x.clone().requires_grad_(True)
    if name == 'Saliency': a = Saliency(m).attribute(x, target=t, abs=True)
    elif name == 'IG': a = IntegratedGradients(m).attribute(x, target=t, baselines=torch.zeros_like(x), n_steps=50, internal_batch_size=len(x))
    elif name == 'InputXGradient': a = InputXGradient(m).attribute(x, target=t)
    elif name == 'GradientShap':
        a = GradientShap(m).attribute(x, baselines=torch.zeros_like(x), target=t, n_samples=n, stdevs=0.0)   # quantus.explain configuration
    elif name == 'SmoothGrad': a = NoiseTunnel(Saliency(m)).attribute(x, nt_type='smoothgrad', nt_samples=n, stdevs=0.15, target=t, abs=False, nt_samples_batch_size=n)
    return a.detach().double()
def batched(m, name, X, T, n, seed, bs=500):
    return torch.cat([explain(m, name, X[i:i+bs], T[i:i+bs], n, seed * 100000 + i) for i in range(0, len(X), bs)])
LABC = {'A': 1, 'B': 2, 'ref': 3, 'det': 0}
NP, NI = 10, 200
for seed in range(5):
    t0 = time.time(); m, acc = train(seed)
    for p in m.parameters(): p.requires_grad_(False)
    rs = np.random.default_rng(2027 + seed); idx = torch.as_tensor(rs.choice(len(Xte), NI, replace=False))
    X = Xte[idx]; tgt = m(X).argmax(1)
    g = torch.Generator().manual_seed(100 + seed); noise = (torch.rand((NI, NP) + X.shape[1:], generator=g) * 0.4 - 0.2)
    Xp = (X[:, None] + noise).reshape(NI * NP, *X.shape[1:]); Tp = tgt.repeat_interleave(NP)
    with torch.no_grad():
        p0 = torch.softmax(m(X), 1).repeat_interleave(NP, 0); p1 = torch.softmax(m(Xp), 1)
    adm, _, _ = P.admissible(p0, p1, Tp)
    rows = []
    for e in EXP:
        budgets = [(5, 'A'), (64, 'B'), (512, 'ref')] if e in STO else [(0, 'det')]
        for n, lab in budgets:
            S = {k: (batched(m, e, X, tgt, n, seed * 1000 + LABC[lab] * 100 + k * 10 + 1), batched(m, e, Xp, Tp, n, seed * 1000 + LABC[lab] * 100 + k * 10 + 2)) for k in (1, 2)}
            A1, A2 = S[1][0].repeat_interleave(NP, 0), S[2][0].repeat_interleave(NP, 0); B1, B2 = S[1][1], S[2][1]
            pt = pair_terms(A1, A2, B1, B2)
            f = lambda u: u.flatten(1)
            ms = ((f(B1) - f(A1)).norm(dim=1) / f(A1).norm(dim=1).clamp_min(1e-12)).view(NI, NP).max(1).values
            nm = lambda u: f(u) / f(u).abs().max(1, keepdim=True).values.clamp_min(1e-12)   # quantus normalise_by_max (default normalise=True)
            msq = ((nm(B1) - nm(A1)).norm(dim=1) / nm(A1).norm(dim=1).clamp_min(1e-12)).view(NI, NP).max(1).values
            d1 = P.eri_distance(f(A1), f(B1)); d_avg = P.eri_distance(f(A1 + A2), f(B1 + B2))
            if e in STO and lab != 'ref':
                C = (batched(m, e, X, tgt, 2 * n, seed * 1000 + LABC[lab] * 100 + 51).repeat_interleave(NP, 0), batched(m, e, Xp, Tp, 2 * n, seed * 1000 + LABC[lab] * 100 + 52))
                d2n = P.eri_distance(f(C[0]), f(C[1]))
            else: d2n = d1
            sn = P.eri_distance(f(S[1][0]), f(S[2][0])).repeat_interleave(NP)
            df = pd.DataFrame(dict(seed=seed, expl=e, n=n, lab=lab, img=np.repeat(idx.numpy(), NP), adm=adm.numpy(), maxsens=np.repeat(ms.numpy(), NP), maxsens_q=np.repeat(msq.numpy(), NP),
                rel=pt['raw_rel'].numpy(), d=d1.numpy(), d2n=d2n.numpy(), d_avg=d_avg.numpy(), d_corr=pt['d_corr'].numpy(), num=pt['num'].numpy(), den=pt['den'].numpy(),
                undef=pt['d_corr_undefined'].numpy(), den2=pt['den2'].numpy(), cross=pt['cross'].numpy(), nA1=f(A1).norm(dim=1).numpy(), nA2=f(A2).norm(dim=1).numpy(), nB1=f(B1).norm(dim=1).numpy(), nB2=f(B2).norm(dim=1).numpy(), clip=pt['d_corr_clipped'].numpy(), sn=sn.numpy()))
            rows.append(df)
    pd.concat(rows).to_csv(f'{OUT}/seed{seed}.csv.gz', index=False)
    json.dump(dict(seed=seed, acc=acc, coverage=float(adm.float().mean()), sec=time.time() - t0), open(f'{OUT}/seed{seed}.json', 'w'))
    print('seed', seed, 'acc', round(acc, 4), 'cov', round(float(adm.float().mean()), 3), round(time.time() - t0), 's', flush=True)
print('ALL_QB_DONE')
