"""Extended exact-reference test (ANALYSIS_PLAN_revision.md, part C): three data sets, ten new MLPs each,
three SmoothGrad settings, and two exact targets: pooled relative sensitivity R and mean directional distance d."""
import os
for v in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]: os.environ[v] = "1"
import sys, json, warnings, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import ndtr
from sklearn.datasets import load_digits, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
warnings.filterwarnings("ignore")
LOAD = dict(Digits=load_digits, WDBC=load_breast_cancer, Wine=load_wine); NS = [4, 16, 64]; SDS = [.1, .3, .5]
NAMES = ["Saliency", "IG"] + [f"SG{s}" for s in SDS]
unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
def job(arg):
    ds, seed = arg; X, y = LOAD[ds](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=20261127, stratify=y)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte); D = Xtr.shape[1]
    clf = MLPClassifier((32,), solver="lbfgs", max_iter=300, random_state=seed).fit(Xtr, ytr)
    W, V = clf.coefs_; b, c = clf.intercepts_
    if V.shape[1] == 1: V, c = np.hstack([-V, V]), np.array([-c[0], c[0]])     # binary logit written as two classes
    acc = float(np.mean((np.maximum(Xte @ W + b, 0) @ V + c).argmax(1) == yte)); wn = np.linalg.norm(W, axis=0)
    logit = lambda x: np.maximum(x @ W + b, 0) @ V + c
    rng = np.random.default_rng(910000 + seed); x = Xte[:128]; t = logit(x).argmax(1)
    cand = x[:, None] + .1 * rng.standard_normal((len(x), 16, D)); keep = logit(cand).argmax(-1) == t[:, None]
    ids = [i for i in range(len(x)) if keep[i].sum() >= 4]; Y = np.array([cand[i, np.where(keep[i])[0][:4]] for i in ids]); x, t = x[ids], t[ids]; N = len(x)
    Z = np.concatenate([x[:, None], Y], 1).reshape(-1, D); T = np.repeat(t, 5); H = Z @ W + b; wt = V[:, T].T
    grad = lambda a: (a * wt) @ W.T
    h0 = b[None]; df = H - h0
    fr = np.where((h0 >= 0) & (H >= 0), 1., np.where((h0 <= 0) & (H <= 0), 0., np.where(h0 > 0, h0 / np.where(df != 0, -df, 1), H / np.where(df != 0, df, 1))))
    refs = [grad(H > 0), Z * grad(fr)] + [grad(ndtr(H / (s * wn))) for s in SDS]
    r = lambda a: a.reshape(N, 5, D)
    def R(a, b_):
        a, b_ = r(a), r(b_); u = ((a[:, 1:] - a[:, :1]) * (b_[:, 1:] - b_[:, :1])).sum(-1).mean(); v = (a[:, 0] * b_[:, 0]).sum(-1).mean()
        return np.sqrt(max(u, 0) / v) if v > 0 else np.nan
    def dist(a): u = unit(r(a)); return np.linalg.norm(u[:, 1:] - u[:, :1], axis=-1).mean()
    def dhat(a, b_):
        a, b_ = r(a), r(b_); M = (a * b_).sum(-1); Ab = (a + b_) / 2
        P = (Ab[:, 1:] * Ab[:, :1]).sum(-1); m0, m1 = M[:, :1], M[:, 1:]; ok = (m0 > 0) & (m1 > 0)
        ch = np.where(ok, P / np.sqrt(np.where(ok, m0 * m1, 1)), np.nan)
        return np.nanmean(np.sqrt(2 - 2 * np.clip(ch, -1, 1))), 1 - ok.mean(), np.nanmean(np.abs(ch[ok]) > 1)
    ref = dict(R=[R(q, q) for q in refs], d=[dist(q) for q in refs]); rows = []
    for blk in range(3):
        maps = []
        for k, s in enumerate(SDS):
            g = np.random.default_rng(920000 + blk * 1000 + seed * 10 + k); sg = np.empty((2, 3, len(Z), D))
            for j in range(0, len(Z), 64):
                sl = slice(j, j + 64); L = len(Z[sl])
                for q in range(2):
                    act = (H[sl][:, None] + (g.standard_normal((L, 64, D)) * s) @ W) > 0
                    for i, n in enumerate(NS): sg[q, i, sl] = (act[:, :n].mean(1) * wt[sl]) @ W.T
            maps.append(sg)
        for i, n in enumerate(NS):
            for k, nm in enumerate(NAMES):
                a, b_ = (refs[k], refs[k]) if k < 2 else maps[k - 2][:, i]; m = (a + b_) / 2
                dc, un, cl = (ref["d"][k], 0, 0) if k < 2 else dhat(a, b_)
                for est, Rv, dv in [("one", R(a, a), dist(a)), ("avg", R(m, m), dist(m)), ("corr", R(a, b_), dc)]:
                    rows.append(dict(data=ds, seed=seed, block=blk, n=n, expl=nm, est=est, R=Rv, d=dv, R_ref=ref["R"][k], d_ref=ref["d"][k], undef=un, clip=cl, acc=acc, inputs=N))
    return rows
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    with Pool(2) as p: f = pd.DataFrame(sum(p.map(job, [(d, s) for d in LOAD for s in range(10, 20)]), []))
    f.to_csv(out + "/scores.csv", index=False); res = []
    for tg in ["R", "d"]:
        for (ds, s, bl, n, e), q in f.groupby(["data", "seed", "block", "n", "est"]):
            a, z = q[tg].values, q[tg + "_ref"].values; sg = q.expl.str.startswith("SG").values
            res.append(dict(target=tg, data=ds, n=n, est=e, win=a.argmin() == z.argmin(), wrong=sum((a[i] - a[j]) * (z[i] - z[j]) < 0 for i, j in itertools.combinations(range(5), 2)), mae=np.abs(a - z)[sg].mean()))
    r = pd.DataFrame(res); r.to_csv(out + "/rankings.csv", index=False)
    print(f.groupby("data")[["acc", "inputs"]].agg(["min", "max"]))
    print(r.groupby(["target", "data", "est"]).agg(win=("win", "sum"), of=("win", "size"), wrong=("wrong", "sum"), mae=("mae", "mean")).round(4))
    print(r.groupby(["target", "n", "est"]).agg(win=("win", "sum"), of=("win", "size"), wrong=("wrong", "sum"), mae=("mae", "mean")).round(4))
    print(f[(f.est == "corr") & f.expl.str.startswith("SG")].groupby(["data", "n"])[["undef", "clip"]].mean().round(4))
    w = f[f.est == "corr"].drop_duplicates(["data", "seed", "expl"]); print(w.loc[w.groupby(["data", "seed"]).d_ref.idxmin()].groupby(["data"]).expl.value_counts()); print(w.loc[w.groupby(["data", "seed"]).R_ref.idxmin()].groupby(["data"]).expl.value_counts())
