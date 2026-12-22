"""Controlled checkpoint selection under shortcut shift (ANALYSIS_PLAN_ckptsel.md). CPU."""
import os, sys, copy, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench import protocol as P
from eribench.noisecorr import pair_terms
from captum.attr import IntegratedGradients, Saliency, NoiseTunnel
torch.set_num_threads(8); OUT = 'results/ckptsel_shortcut'; os.makedirs(OUT, exist_ok=True)
W = torch.ones(5) / 5 ** .5
def data(n, p, g):
    c, z = torch.randn(n, 5, generator=g), torch.randn(n, 5, generator=g)
    y = ((c @ W + 0.5 * torch.randn(n, generator=g)) > 0).long()
    a = torch.where(torch.rand(n, generator=g) < p, 1.0, -1.0)
    s = 1.5 * (a * (2 * y - 1))[:, None] * (torch.ones(5) / 5 ** .5) + torch.randn(n, 5, generator=g)
    return torch.cat([c, s, z], 1), y, (a > 0).long()
def mlp(): return torch.nn.Sequential(torch.nn.Linear(15, 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 2))
@torch.no_grad()
def acc(m, x, y): return (m(x).argmax(1) == y).float().mean().item()
@torch.no_grad()
def reliance(m, x, y, g):
    base = acc(m, x, y); dr = {}
    for nm, sl in (('s', slice(5, 10)), ('c', slice(0, 5))):
        xx = x.clone(); xx[:, sl] = x[torch.randperm(len(x), generator=g)][:, sl]; dr[nm] = max(base - acc(m, xx, y), 0)
    return dr['s'] / max(dr['s'] + dr['c'], 1e-9)
def expl(m, nm, x, t, n, seed):
    torch.manual_seed(seed); x = x.clone().requires_grad_(True)
    if nm == 'IG': return IntegratedGradients(m).attribute(x, target=t, baselines=torch.zeros_like(x), n_steps=32).detach()
    return NoiseTunnel(Saliency(m)).attribute(x, nt_type='smoothgrad', nt_samples=n, stdevs=0.3, target=t, abs=False).detach()
def eri_scores(m, x, g, seed):
    with torch.no_grad(): p0 = torch.softmax(m(x), 1)
    t = p0.argmax(1); R = {}
    xp = torch.cat([x + 0.1 * torch.randn(x.shape, generator=g) for _ in range(8)]); tp = t.repeat(8)
    with torch.no_grad(): p1 = torch.softmax(m(xp), 1)
    adm = P.admissible(p0.repeat(8, 1), p1, tp)[0]
    A = expl(m, 'IG', x, t, 0, seed).repeat(8, 1); B = expl(m, 'IG', xp, tp, 0, seed)
    rel = (B - A).norm(dim=1) / A.norm(dim=1).clamp_min(1e-12)
    R['maxsens_IG'] = rel.view(8, -1).max(0).values.mean().item(); R['rel_IG'] = rel[adm].mean().item(); R['d_IG'] = P.eri_distance(A, B)[adm].mean().item()
    A1, A2 = expl(m, 'SG', x, t, 8, seed + 1).repeat(8, 1), expl(m, 'SG', x, t, 8, seed + 2).repeat(8, 1)
    B1, B2 = expl(m, 'SG', xp, tp, 8, seed + 3), expl(m, 'SG', xp, tp, 8, seed + 4)
    pt = pair_terms(A1.double(), A2.double(), B1.double(), B2.double())
    R['davg_SG'] = P.eri_distance(A1 + A2, B1 + B2)[adm].mean().item(); R['dcorr_SG'] = pt['d_corr'][adm].nanmean().item()
    R['fail_SG'] = (pt['d_corr_clipped'] + pt['d_corr_undefined'])[adm].mean().item(); R['d_SG'] = P.eri_distance(A1, B1)[adm].mean().item()
    C1, C2 = expl(m, 'SG', x, t, 16, seed + 5).repeat(8, 1), expl(m, 'SG', xp, tp, 16, seed + 6); R['d2n_SG'] = P.eri_distance(C1, C2)[adm].mean().item()
    R['coverage'] = adm.float().mean().item(); return R
rows = []
for env, p_tr in (('shortcut', 0.95), ('no_shortcut', 0.5)):
    for seed in range(10):
        g = torch.Generator().manual_seed(1000 * (env == 'shortcut') + seed); torch.manual_seed(seed)
        Xtr, Ytr, _ = data(6000, p_tr, g); Xv, Yv, _ = data(3000, p_tr, g); Xc, Yc, _ = data(5000, p_tr, g)
        Xs, Ys, Gs = data(5000, 0.10 if env == 'shortcut' else 0.5, g)
        m = mlp(); opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4); ck = []
        for ep in range(60):
            m.train(); perm = torch.randperm(6000, generator=g)
            for i in range(0, 6000, 64):
                b = perm[i:i+64]; opt.zero_grad(); torch.nn.functional.cross_entropy(m(Xtr[b]), Ytr[b]).backward(); opt.step()
            m.eval(); ck.append(copy.deepcopy(m.state_dict()))
        for ep, sd in enumerate(ck):
            m.load_state_dict(sd); va = acc(m, Xv, Yv)
            with torch.no_grad():
                ls = torch.log_softmax(m(Xs), 1); ps = ls.exp(); pred = ps.argmax(1)
            conf = ps.max(1).values; corr = (pred == Ys).float(); bins = torch.clamp((conf * 15).long(), max=14)
            ece = sum((bins == b).float().mean().item() * abs(corr[bins == b].mean().item() - conf[bins == b].mean().item()) for b in range(15) if (bins == b).any())
            wg = min((pred[(Ys == yy) & (Gs == gg)] == yy).float().mean().item() for yy in (0, 1) for gg in (0, 1) if ((Ys == yy) & (Gs == gg)).any())
            rows.append(dict(env=env, seed=seed, epoch=ep + 1, val_acc=va, clean_acc=acc(m, Xc, Yc), shift_acc=corr.mean().item(), worst_group=wg,
                             nll=-ls.gather(1, Ys[:, None]).mean().item(), ece=ece, val_reliance=reliance(m, Xv, Yv, g), test_reliance=reliance(m, Xs, Ys, g)))
        df = pd.DataFrame([r for r in rows if r['env'] == env and r['seed'] == seed]); best = df.val_acc.max()
        for ep in df[df.val_acc >= best - 0.005].epoch:
            m.load_state_dict(ck[ep - 1]); Rv = eri_scores(m, Xv[:500], g, 10000 * seed + ep); Rt = eri_scores(m, Xs[:500], g, 20000 * seed + ep)
            for r in rows:
                if r['env'] == env and r['seed'] == seed and r['epoch'] == ep: r.update({f'val_{k}': v for k, v in Rv.items()}); r.update(test_d_IG=Rt['d_IG'], eligible=True)
        print(env, seed, 'eligible', int((df.val_acc >= best - 0.005).sum()), 'val_rel range', round(df.val_reliance.min(), 2), round(df.val_reliance.max(), 2), 'shift acc range', round(df.shift_acc.min(), 3), round(df.shift_acc.max(), 3), flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/checkpoints.csv', index=False); print('CK_DONE')
