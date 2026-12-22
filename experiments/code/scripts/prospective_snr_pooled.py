"""Prospective SNR validation on HAR with Expected Gradients. --stage check|calib|predict|final"""
import os, sys, json, time, argparse, subprocess, datetime, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench.tabular_data import load_har
from eribench import protocol as P
from eribench.noisecorr import pair_terms
ap = argparse.ArgumentParser(); ap.add_argument('--stage', required=True); a = ap.parse_args()
torch.set_num_threads(4); torch.set_default_dtype(torch.float64); OUT = 'results/prospective_snr'; os.makedirs(OUT, exist_ok=True)
def moments(A1, A2, B1, B2):
    pt = pair_terms(A1, A2, B1, B2); return pt
if a.stage == 'check':   # synthetic: known mu, Sigma; verify pair_terms unbiasedness, kappa moment identity, doubled budget
    rng = np.random.default_rng(0); D = 300; R = 4000; mu = rng.standard_normal(D); mup = 0.7 * mu + 0.5 * rng.standard_normal(D)
    lam = np.linspace(0.2, 3, D); m_call = 8
    def call(mu_, m): return torch.tensor(mu_ + rng.standard_normal((R, D)) * np.sqrt(lam / m))
    A1, A2, B1, B2 = call(mu, m_call), call(mu, m_call), call(mup, m_call), call(mup, m_call); pt = pair_terms(A1, A2, B1, B2)
    print('E den vs |mu|^2', round(pt['den'].mean().item(), 2), round(mu @ mu, 2), ' E cross vs <mu,mu\'>', round(pt['cross'].mean().item(), 2), round(mu @ mup, 2))
    rho = m_call * (mu @ mu) / lam.sum(); rhop = m_call * (mup @ mup) / lam.sum()
    Ab, Bb = (A1 + A2) / 2, (B1 + B2) / 2; k = ((1 + 1 / (2 * rho)) * (1 + 1 / (2 * rhop))) ** -.5
    mr = (Ab * Bb).sum(1).mean() / np.sqrt((Ab * Ab).sum(1).mean() * (Bb * Bb).sum(1).mean())
    print('moment ratio of averaged calls', round(mr.item(), 4), 'kappa*cos (rho_avg=2 rho)', round(k * mu @ mup / np.linalg.norm(mu) / np.linalg.norm(mup), 4))
    rho_hat = (pt['den'].sum() / (0.5 * ((A1 - A2) ** 2).sum())).item(); print('pooled rho-hat', round(rho_hat, 3), 'true', round(rho, 3)); sys.exit()
X, y, Xte, yte = None, None, None, None
d = load_har(); Xtr, ytr, Xte, yte = [torch.as_tensor(np.asarray(d[k])) for k in ('x_train', 'y_train', 'x_test', 'y_test')]
Xtr, Xte = Xtr.double(), Xte.double(); ytr, yte = ytr.long(), yte.long()
torch.manual_seed(0); model = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, int(ytr.max()) + 1))
opt = torch.optim.Adam(model.parameters(), 1e-3); g0 = torch.Generator().manual_seed(0)
for ep in range(20):
    perm = torch.randperm(len(Xtr), generator=g0)
    for i in range(0, len(Xtr), 128):
        b = perm[i:i+128]; opt.zero_grad(); nn.functional.cross_entropy(model(Xtr[b]), ytr[b]).backward(); opt.step()
model.eval(); [p.requires_grad_(False) for p in model.parameters()]
acc = (model(Xte).argmax(1) == yte).double().mean().item()
idx = np.random.RandomState(2027).permutation(len(Xte)); SETS = {'calib': idx[:100], 'final': idx[100:500], 'pooled': idx[500:1700]}
def grad(x, t):
    x = x.clone().requires_grad_(True); g, = torch.autograd.grad(model(x).gather(1, t[:, None]).sum(), x); return g
def explain(e, x, t, n, seed):
    gen = torch.Generator().manual_seed(seed)
    if e == 'Saliency': return grad(x, t)
    if e == 'IG': return sum(grad(x * k / 32, t) for k in range(1, 33)) / 32 * x
    out = torch.zeros_like(x)
    for _ in range(n):
        if e == 'SmoothGrad': out += grad(x + 0.3 * torch.randn(x.shape, generator=gen), t)
        else:
            b = Xtr[torch.randint(0, len(Xtr), (len(x),), generator=gen)]; al = torch.rand(len(x), 1, generator=gen); out += grad(b + al * (x - b), t) * (x - b)
    return out / n
def run(stage, budgets):
    ii = SETS[stage]; x = Xte[ii]; gp = torch.Generator().manual_seed(7); xp = x + 0.1 * torch.randn(x.shape, generator=gp)
    with torch.no_grad(): p0, p1 = torch.softmax(model(x), 1), torch.softmax(model(xp), 1)
    t = p0.argmax(1); adm = P.admissible(p0, p1, t)[0].numpy(); rows = []
    for e in ['Saliency', 'IG', 'SmoothGrad', 'ExpGrad']:
        for n in (budgets + [512]) if e in ('SmoothGrad', 'ExpGrad') else [0]:
            import zlib; base = (zlib.crc32(f'{stage}|{e}|{n}'.encode()) % 10**6) * 10
            A1, A2 = explain(e, x, t, n, base + 1), explain(e, x, t, n, base + 2); B1, B2 = explain(e, xp, t, n, base + 3), explain(e, xp, t, n, base + 4)
            pt = pair_terms(A1, A2, B1, B2)
            rows.append(pd.DataFrame(dict(stage=stage, expl=e, n=n, i=ii, adm=adm, num=pt['num'].numpy(), den=pt['den'].numpy(), den2=pt['den2'].numpy(), cross=pt['cross'].numpy(),
                sx=((A1 - A2) ** 2).sum(1).numpy(), sxp=((B1 - B2) ** 2).sum(1).numpy(), avg_in=((A1 + A2) * (B1 + B2)).sum(1).numpy() / 4, avg_na=((A1 + A2) ** 2).sum(1).numpy() / 4, avg_nb=((B1 + B2) ** 2).sum(1).numpy() / 4,
                d=P.eri_distance(A1, B1).numpy(), d_avg=P.eri_distance(A1 + A2, B1 + B2).numpy(), cos_avg=torch.nn.functional.cosine_similarity(A1 + A2, B1 + B2).numpy(),
                d_corr=pt['d_corr'].numpy(), clip=pt['d_corr_clipped'].numpy(), undef=pt['d_corr_undefined'].numpy(), d_self=P.eri_distance(A1, A2).numpy())))
    return pd.concat(rows), float(adm.mean())
commit = subprocess.run(['git', '-C', '../ERI-github', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
if a.stage == 'calib':
    t0 = time.time(); df, cov = run('calib', [8]); df.to_csv(f'{OUT}/har_calib.csv', index=False); print('calib done', round(time.time() - t0), 's acc', round(acc, 4), 'cov', cov)
if a.stage == 'predict':
    df = pd.read_csv(f'{OUT}/har_calib.csv'); df = df[df.adm]; rng = np.random.default_rng(1); pred = dict(created=datetime.datetime.now().isoformat(), commit=commit, model_test_acc=acc, rule='kappa_n=[(1+1/(2*rho8*n/8))^2]^-1/2; sim_avg=kappa_n*c_mom; d_avg_pred=sqrt(2-2*kappa_n*c_mom) [approx]', explainers={})
    def stats(g8, gr):
        rho8 = g8.den.sum() / (0.5 * g8.sx.sum()); c = gr.cross.sum() / np.sqrt(gr.den.sum() * gr.den2.sum()); return rho8, c
    det = {e: df[df.expl == e].d.mean() for e in ['Saliency', 'IG']}; pred['det_mean_d'] = det
    for e in ['SmoothGrad', 'ExpGrad']:
        g8, gr = df[(df.expl == e) & (df.n == 8)].reset_index(drop=True), df[(df.expl == e) & (df.n == 512)].reset_index(drop=True)
        B = []
        for _ in range(2000):
            k = rng.integers(0, len(g8), len(g8)); B.append(stats(g8.iloc[k], gr.iloc[k]))
        rho8, c = stats(g8, gr); B = np.array(B); P_ = dict(rho8=rho8, rho8_ci=np.percentile(B[:, 0], [2.5, 97.5]).tolist(), c_mom_ref=c, c_ci=np.percentile(B[:, 1], [2.5, 97.5]).tolist(), by_n={})
        for n in [4, 32]:
            ra = 2 * rho8 * n / 8; kap = 1 / (1 + 1 / ra); kb = 1 / (1 + 1 / (2 * B[:, 0] * n / 8))
            P_['by_n'][n] = dict(rho_call=rho8 * n / 8, kappa=kap, kappa_ci=np.percentile(kb, [2.5, 97.5]).tolist(), sim_avg_pred=kap * c, sim_avg_ci=np.percentile(kb * B[:, 1], [2.5, 97.5]).tolist(),
                                 d_avg_pred_approx=float(np.sqrt(max(0, 2 - 2 * kap * c))), d_corr_target=float(np.sqrt(max(0, 2 - 2 * c))),
                                 regime=('averaging adequate' if kap >= 0.98 else 'correction unreliable (tested-regime label)' if rho8 * n / 8 < 0.5 else 'correction improves'),
                                 fail_bound=float((2 * rho8 * n / 8 + 1) / (rho8 * n / 8 + 1) ** 2))
        pred['explainers'][e] = P_
    for n in [4, 32]:
        sc_avg = {**det, **{e: pred['explainers'][e]['by_n'][n]['d_avg_pred_approx'] for e in ['SmoothGrad', 'ExpGrad']}}; sc_cor = {**det, **{e: pred['explainers'][e]['by_n'][n]['d_corr_target'] for e in ['SmoothGrad', 'ExpGrad']}}
        pred[f'rank_avg_n{n}'] = sorted(sc_avg, key=sc_avg.get); pred[f'rank_corr_n{n}'] = sorted(sc_cor, key=sc_cor.get)
    json.dump(pred, open(f'{OUT}/predictions_har.json', 'w'), indent=1, default=float); print(json.dumps(pred, indent=1, default=lambda v: round(float(v), 4)))
if a.stage == 'pooled':
    t0 = time.time(); df, cov = run('pooled', [4, 32]); df['chunk'] = df.groupby(['expl', 'n']).cumcount() // 100; df.to_csv(f'{OUT}/har_pooled.csv', index=False); print('pooled done', round(time.time() - t0), 's cov', cov)
if a.stage == 'final':
    assert os.path.exists(f'{OUT}/predictions_har.json'); t0 = time.time(); df, cov = run('final', [4, 32]); df.to_csv(f'{OUT}/har_final.csv', index=False); print('final done', round(time.time() - t0), 's cov', cov)
