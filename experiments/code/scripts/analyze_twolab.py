"""Two-laboratory ranking reproducibility from the cached ImageNet self-noise sweep (plan: ANALYSIS_PLAN_twolab.md)."""
import glob, os, json, re
import numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), "..", "results"); OUT = os.path.join(R, "tables", "twolab"); os.makedirs(OUT, exist_ok=True)
rows = []
for f in glob.glob(os.path.join(R, "selfnoise", "imagenet_*_seed*_*_n*.csv")):
    m, s, e, n = re.match(r".*imagenet_(.+)_seed(\d)_(\w+?)_n(\d+)\.csv", f).groups()
    q = pd.read_csv(f); q["model"], q["seed"], q["expl"], q["n"] = m, int(s), e, int(n); rows.append(q)
S = pd.concat(rows, ignore_index=True)
EXP = ["Saliency", "IG", "SmoothGrad", "GradientSHAP"]; SC = ["raw_rel", "d", "avg_rel", "d_avg", "d_corr", "Rhat"]
rng = np.random.default_rng(5); B = 1000
def lab(q, n):
    """per-image score table for a lab at budget n: deterministic explainers use n=0 files."""
    parts = []
    for e in EXP:
        z = q[(q.expl == e) & (q.n == (0 if e in ("Saliency", "IG") else n))][["sample", "raw_rel", "d", "avg_rel", "d_avg", "d_corr", "num", "den"]].copy()
        if e in ("Saliency", "IG"): z["d_avg"], z["avg_rel"], z["d_corr"] = z.d, z.raw_rel, z.d   # deterministic: second call identical
        z["expl"] = e; parts.append(z)
    return pd.concat(parts)
def ranks(T, idx_imgs):
    sub = T[T["sample"].isin(idx_imgs)] if idx_imgs is not None else T
    out = {}
    for c in SC:
        if c == "Rhat":
            g = sub.groupby("expl"); v = (g.num.sum().clip(lower=0) / g.den.sum()) ** .5
        else:
            v = sub.groupby("expl")[c].mean()
        out[c] = v.reindex(EXP).values
    return out
def agree(a, b):
    tau = stats.kendalltau(a, b)[0]; top = int(np.argmin(a) == np.argmin(b))
    rev = sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i in range(4) for j in range(i + 1, 4))
    return tau, top, rev
res, boots = [], {}
for (m, s), q in S.groupby(["model", "seed"]):
    for nb in (4, 16):
        A, Bt = lab(q, nb), lab(q, 64)
        valid = set.intersection(*[set(g) for T in (A, Bt) for g in [T.groupby("sample").d_corr.apply(lambda v: v.notna().all() and len(v) == 4)] for g in [g[g].index]])
        allimg = set(A["sample"]); cov = len(valid) / len(allimg)
        A, Bt = A[A["sample"].isin(valid)], Bt[Bt["sample"].isin(valid)]
        vi = np.array(sorted(valid))
        def arr(T):
            P = {c: T.pivot_table(index="sample", columns="expl", values=c).reindex(index=vi, columns=EXP).values for c in SC[:-1] + ["num", "den"]}
            return P
        PA, PB = arr(A), arr(Bt)
        def rk(P, idx):
            o = {c: P[c][idx].mean(0) for c in SC[:-1]}
            o["Rhat"] = (P["num"][idx].sum(0).clip(min=0) / P["den"][idx].sum(0)) ** .5; return o
        full = np.arange(len(vi)); ra, rb = rk(PA, full), rk(PB, full)
        r = dict(model=m, seed=s, labA=nb, labB=64, images=len(valid), coverage=cov)
        bt = {c: [] for c in SC}
        for c in SC: r[f"tau_{c}"], r[f"top_{c}"], r[f"rev_{c}"] = agree(ra[c], rb[c])
        for _ in range(B):
            idx = rng.integers(0, len(vi), len(vi)); xa, xb = rk(PA, idx), rk(PB, idx)
            for c in SC: bt[c].append(agree(xa[c], xb[c])[0])
        boots[(m, s, nb)] = {c: np.array(v) for c, v in bt.items()}; res.append(r)
Rs = pd.DataFrame(res); Rs.to_csv(os.path.join(OUT, "conditions.csv"), index=False)
summ = {}
for nb in (4, 16):
    q = Rs[Rs.labA == nb]; keys = [(m, s, nb) for m, s in zip(q.model, q.seed)]
    for c in SC:
        summ[f"n{nb}_{c}"] = dict(tau=float(q[f"tau_{c}"].mean()), top_agree=float(q[f"top_{c}"].mean()), rev=float(q[f"rev_{c}"].mean()),
                                   ci=np.nanpercentile(np.nanmean([boots[k][c] for k in keys], 0), [2.5, 97.5]).tolist(), nan_boot=float(np.isnan(np.stack([boots[k][c] for k in keys])).mean()))
    fam = {}
    for name, (x, y) in {"dcorr_vs_rel": ("d_corr", "raw_rel"), "dcorr_vs_avgrel": ("d_corr", "avg_rel"), "Rhat_vs_rel": ("Rhat", "raw_rel")}.items():
        diff = np.nanmean([boots[k][x] - boots[k][y] for k in keys], 0); est = float((q[f"tau_{x}"] - q[f"tau_{y}"]).mean())
        p = min(1, 2 * min((diff <= 0).mean(), (diff >= 0).mean()) + 1 / B)
        fam[name] = dict(diff=est, ci=np.nanpercentile(diff, [2.5, 97.5]).tolist(), p=p)
    o = sorted(fam, key=lambda k: fam[k]["p"]); run = 0
    for i, k in enumerate(o): run = max(run, min(1, (len(o) - i) * fam[k]["p"])); fam[k]["p_holm"] = run
    summ[f"family_n{nb}"] = fam
    summ[f"coverage_n{nb}"] = float(q.coverage.mean())
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
print(Rs.groupby(["labA", "model"])[[f"tau_{c}" for c in SC] + [f"top_{c}" for c in SC]].mean().round(2).to_string())
