"""Exploratory held-out review analysis on unmodified ImageNet models (existing evidence runs).
Seed-1 results were inspected earlier, so this is exploratory, not confirmatory.
Event: TV >= median TV of the VALIDATION images' admissible pairs (per model, seed, explainer, n);
images split 50/50 per model and seed (all pairs of an image in one split). Each score's threshold
is the top-budget quantile on validation, applied unchanged to test. Budgets 20% and 50%.
Pairs: admissible and all scores defined (common valid pairs). CIs: joint image bootstrap.
Usage: python scripts/analyze_review_imagenet.py --paper <paper dir>"""
import argparse, glob, os, json
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--paper", required=True); ap.add_argument("--boot", type=int, default=1000); a = ap.parse_args()
R = os.path.join(os.path.dirname(__file__), "..", "results"); TB = os.path.join(a.paper, "tables")
STO = ("SmoothGrad", "GradientSHAP"); KEY = ["model", "seed", "image_id", "kind", "alpha"]
def load(d, n):
    fs = glob.glob(os.path.join(R, d, "*", "seed*", "*.csv"))
    return pd.concat([pd.read_csv(f).assign(nsamp=n) for f in fs], ignore_index=True)
orig, eqc, n4 = load("evidence_imagenet", 16), load("evidence_imagenet_eqc", 16), load("evidence_imagenet_n4", 4)
full = pd.concat([eqc, orig[orig.d_avg.notna()]], ignore_index=True).drop_duplicates(KEY + ["explainer", "nsamp"])
D = pd.concat([full, n4], ignore_index=True)
D["eri"] = np.where(D.explainer.isin(STO), D.d_corr, D.d)
SC = ["eri", "d", "d_avg", "rel", "rel_avg", "raw", "input_change"]
D = D[(D.admissible == 1)].dropna(subset=SC + ["tv"]).copy()
rng = np.random.default_rng(3); rows = []; cells = {}
for (m, s, e, n), q in D.groupby(["model", "seed", "explainer", "nsamp"]):
    ims = np.sort(q.image_id.unique()); perm = np.random.RandomState(int(s) * 7 + 1).permutation(ims)
    val = set(perm[: len(ims) // 2]); V, T = q[q.image_id.isin(val)], q[~q.image_id.isin(val)].copy()
    tau = V.tv.median(); T["ev"] = (T.tv >= tau).astype(int)
    for b in (0.2, 0.5):
        for c in SC: T[f"f{b}_{c}"] = (T[c] >= np.quantile(V[c], 1 - b)).astype(int)
    cells[(m, s, e, n)] = T.reset_index(drop=True)
def recall(T, b, c, idx=None):
    T = T if idx is None else T.iloc[idx]; ev = T.ev.values
    return (T[f"{b}_{c}"].values * ev).sum() / max(ev.sum(), 1) if False else (T[f"f{b}_{c}"].values * ev).sum() / max(ev.sum(), 1)
# joint bootstrap draws of test images per (model, seed)
DR = {}
for (m, s, e, n), T in cells.items():
    if (m, s) not in DR:
        ims = np.sort(T.image_id.unique()); DR[(m, s)] = [ims[rng.integers(0, len(ims), len(ims))] for _ in range(a.boot)]
for (m, s, e, n), T in cells.items():
    gi = T.groupby("image_id").indices; E0 = np.array([], int)
    for b in (0.2, 0.5):
        base = {c: recall(T, b, c) for c in SC}
        bt = {c: [] for c in SC}
        for k in range(a.boot):
            idx = np.concatenate([gi.get(i, E0) for i in DR[(m, s)][k]])
            for c in SC: bt[c].append(recall(T, b, c, idx))
        r = dict(model=m, seed=s, explainer=e, n=n, budget=b, test_pairs=len(T), events=int(T.ev.sum()), prevalence=T.ev.mean(),
                 **{f"rec_{c}": base[c] for c in SC},
                 **{f"prec_{c}": T.ev[T[f"f{b}_{c}"] == 1].mean() for c in ["eri", "d_avg", "rel_avg"]})
        for ref in ["rel_avg", "d_avg", "rel", "raw"]:
            dd = np.array(bt["eri"]) - np.array(bt[ref]); r[f"diff_{ref}"] = base["eri"] - base[ref]
            r[f"lo_{ref}"], r[f"hi_{ref}"] = np.percentile(dd, [2.5, 97.5])
        r["_bt"] = {c: np.array(bt[c]) for c in ["eri", "rel_avg", "d_avg", "raw"]}
        rows.append(r)
Rw = pd.DataFrame(rows)
# pooled over stochastic cells (models fixed; joint image bootstrap), per budget, vs rel_avg and d_avg
pool = {}
for b in (0.2, 0.5):
    for grp, msk in [("stochastic", Rw.explainer.isin(STO)), ("deterministic", ~Rw.explainer.isin(STO))]:
        q = Rw[(Rw.budget == b) & msk]
        for ref in ["rel_avg", "d_avg", "raw"]:
            bt = np.mean([r["_bt"]["eri"] - r["_bt"][ref] for _, r in q.iterrows()], 0)
            pool[f"{grp}_{int(100*b)}_{ref}"] = [float(q[f"diff_{ref}"].mean()), *np.percentile(bt, [2.5, 97.5]).tolist(), len(q)]
out = os.path.join(R, "tables", "review_imagenet"); os.makedirs(out, exist_ok=True)
Rw.drop(columns="_bt").to_csv(os.path.join(out, "cells.csv"), index=False)
json.dump(pool, open(os.path.join(out, "pooled.json"), "w"), indent=1)
for k, v in pool.items(): print(k, [round(x, 3) for x in v])
pos = Rw[(Rw.lo_rel_avg > 0)]; neg = Rw[(Rw.hi_rel_avg < 0)]
print("cells", len(Rw), "CI>0 vs rel_avg", len(pos), "CI<0", len(neg)); print(pos[["model", "seed", "explainer", "n", "budget", "diff_rel_avg"]].round(3).to_string())
print(neg[["model", "seed", "explainer", "n", "budget", "diff_rel_avg"]].round(3).to_string())
print("prevalence", Rw.prevalence.describe().round(3).to_dict())
