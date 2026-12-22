"""Ranking agreement (Table 2) under the full admissibility rule, and effect of excluding undefined images.
Plan: ANALYSIS_PLAN_revision.md, parts A and B."""
import sys, os, glob, re, json
import numpy as np, pandas as pd
from scipy.stats import kendalltau
SN, ADM, OUT = sys.argv[1:4]
EXP = ["Saliency", "IG", "SmoothGrad", "GradientSHAP"]; DET = EXP[:2]
SC = ["raw_rel", "d", "avg_rel", "d_avg", "d_corr"]; B = 2000
rng = np.random.default_rng(20261222)
adm = pd.read_csv(ADM); g = adm.groupby(["model", "seed", "sample"]).agg(k=("same_class", "sum"), ok=("admissible", "sum")).reset_index()
g["full"] = (g.k > 0) & (g.k == g.ok)
S = []
for f in glob.glob(SN + "/imagenet_*_n*.csv"):
    m, s, e, n = re.match(r".*imagenet_(.+)_seed(\d)_(\w+?)_n(\d+)\.csv", f).groups()
    q = pd.read_csv(f); q["model"], q["seed"], q["expl"], q["n"] = m, int(s), e, int(n); S.append(q)
S = pd.concat(S); conds = [c for c, q in S.groupby(["model", "seed"]) if q.d_corr.notna().any()]
def cube(q, n, col):
    r = []
    for e in EXP:
        z = q[(q.expl == e) & (q.n == (0 if e in DET else n))].set_index("sample")
        c = {"d_avg": "d", "avg_rel": "raw_rel", "d_corr": "d"}.get(col, col) if e in DET else col
        r.append(z[c].rename(e))
    return pd.concat(r, axis=1)
def tau_rows(X, Y):                      # rows: bootstrap, cols: explainers
    t = 0
    for i in range(4):
        for j in range(i + 1, 4): t = t + np.sign((X[:, i] - X[:, j]) * (Y[:, i] - Y[:, j]))
    return t / 6
res = {}
for rule in ["same_class", "full_rule"]:
    for nb in (4, 16):
        tab = {}; boot = {c: [] for c in SC}; imgs = tot = 0; tops = {c: [] for c in SC}; per = []
        for (m, s) in conds:
            q = S[(S.model == m) & (S.seed == s)]
            A = {c: cube(q, nb, c) for c in SC}; Z = {c: cube(q, 64, c) for c in SC}
            ok = A["d_corr"].notna().all(axis=1) & Z["d_corr"].notna().all(axis=1)
            ids = ok.index
            if rule == "full_rule":
                keep = set(g[(g.model == m) & (g.seed == s) & g.full]["sample"]); inn = pd.Series([i in keep for i in ids], ids)
            else: inn = pd.Series(True, ids)
            tot += inn.sum(); use = ids[ok & inn]; imgs += len(use); per.append(len(use))
            W = rng.multinomial(len(use), np.ones(len(use)) / len(use), size=B) / len(use)
            for c in SC:
                a, z = A[c].loc[use].values, Z[c].loc[use].values
                tab.setdefault(c, []).append(kendalltau(a.mean(0), z.mean(0))[0]); tops[c].append(a.mean(0).argmin() == z.mean(0).argmin())
                boot[c].append(tau_rows(W @ a, W @ z))
        bm = {c: np.mean(boot[c], 0) for c in SC}
        fam = {}
        for c in ["raw_rel", "avg_rel", "d_avg"]:
            diff = bm["d_corr"] - bm[c]; fam[c] = max(min(1, 2 * min((diff <= 0).mean(), (diff >= 0).mean())), 1 / B)
        run = 0; holm = {}
        for i, c in enumerate(sorted(fam, key=fam.get)): run = max(run, min(1, (3 - i) * fam[c])); holm[c] = run
        res[f"{rule}_n{nb}"] = dict(conditions=len(conds), images=int(imgs), available=int(tot), min_images=int(min(per)),
            tau={c: round(float(np.mean(tab[c])), 3) for c in SC}, top={c: round(float(np.mean(tops[c])), 3) for c in SC},
            ci={c: np.round(np.percentile(bm[c], [2.5, 97.5]), 3).tolist() for c in SC}, p_holm=holm)
# ---- Part B
def pooled(q, e, n):
    z = q[(q.expl == e) & (q.n == (0 if e in DET else n))]
    if e in DET: return z.d.mean()       # only used through pooled terms below
    return z
for nb in (4, 16):
    out = {k: [] for k in ["raw_rel", "d", "avg_rel", "d_avg", "d_corr_available", "d_corr_sqrt2", "pooled_corr", "pooled_avg_missing"]}; und = 0
    for (m, s) in conds:
        q = S[(S.model == m) & (S.seed == s)]
        def mean(c, n, fill=None):
            X = cube(q, n, c); X = X.fillna(fill) if fill else X; return X.mean().values
        for c in ["raw_rel", "d", "avg_rel", "d_avg"]: out[c].append(kendalltau(mean(c, nb), mean(c, 64))[0])
        out["d_corr_available"].append(kendalltau(mean("d_corr", nb), mean("d_corr", 64))[0])
        out["d_corr_sqrt2"].append(kendalltau(mean("d_corr", nb, 2 ** .5), mean("d_corr", 64, 2 ** .5))[0])
        def pc(n):
            v = []
            for e in EXP:
                z = q[(q.expl == e) & (q.n == (0 if e in DET else n))]; w = z.n_kept
                M, M2, P = (z.den * w).sum(), (z.den2 * w).sum(), (z.cross * w).sum()
                v.append(np.sqrt(max(0, 2 - 2 * min(1, P / np.sqrt(M * M2)))) if M > 0 and M2 > 0 else np.nan)
            return np.array(v)
        a, z = pc(nb), pc(64); und += int(np.isnan(a).any() or np.isnan(z).any()); out["pooled_corr"].append(kendalltau(a, z)[0])
    res[f"all_images_n{nb}"] = dict(tau={k: round(float(np.nanmean(v)), 3) for k, v in out.items() if v}, pooled_undefined=und)
K = S[S.set_index(["model", "seed"]).index.isin(conds)]
r = K[K.expl.isin(EXP[2:])].groupby(["expl", "n"]).apply(lambda q: pd.Series(dict(images=len(q), pair_undefined=np.average(q.d_corr_undef_frac, weights=q.n_kept), pair_clipped=np.average(q.d_corr_clip_frac, weights=q.n_kept), image_undefined=q.d_corr.isna().mean())))
res["failure_rates"] = {f"{a}_n{b}": {k: round(float(v), 4) for k, v in x.items()} for (a, b), x in r.iterrows()}
json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res, indent=1))
