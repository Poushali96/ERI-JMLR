"""Independent verification of the two-lab analysis (written separately from analyze_twolab.py).
Reads the raw sweep files directly, recomputes per-condition explainer means, Kendall tau, top agreement,
bootstrap CIs (own RNG) and Holm; reports coverage, clipping/undefined rates, missing conditions,
deterministic-pair floor, and per model x seed comparisons against both equal-compute baselines."""
import glob, os, re, json
import numpy as np, pandas as pd
from scipy.stats import kendalltau
R = os.path.join(os.path.dirname(__file__), "..", "results"); OUT = os.path.join(R, "tables", "twolab"); EXP = ["Saliency", "IG", "SmoothGrad", "GradientSHAP"]
F = {}
for f in glob.glob(os.path.join(R, "selfnoise", "imagenet_*_seed*_*_n*.csv")):
    m, s, e, n = re.match(r".*imagenet_(.+)_seed(\d)_(\w+?)_n(\d+)\.csv", f).groups(); F[(m, int(s), e, int(n))] = pd.read_csv(f)
conds = sorted({(m, s) for m, s, e, n in F})
# 1. missing conditions: which columns exist
miss = {}
for m, s in conds:
    cols = set(F[(m, s, "SmoothGrad", 4)].columns)
    if "d_corr" not in cols: miss[f"{m}_seed{s}"] = sorted(cols)
print("1. conditions without corrected/two-call columns:", list(miss), "\n   available columns:", next(iter(miss.values())) if miss else None)
# helper: per-image table for a lab
def tab(m, s, n):
    out = {}
    for e in EXP:
        q = F[(m, s, e, 0 if e in ("Saliency", "IG") else n)].set_index("sample")
        d = pd.DataFrame(index=q.index)
        d["rel"] = q.raw_rel; d["d"] = q.d
        d["avg_rel"] = q.avg_rel if "avg_rel" in q else (q.raw_rel if e in ("Saliency", "IG") else np.nan)
        d["d_avg"] = q.d_avg if "d_avg" in q else (q.d if e in ("Saliency", "IG") else np.nan)
        d["d_corr"] = q.d_corr if "d_corr" in q else (q.d if e in ("Saliency", "IG") else np.nan)
        d["clip"] = q.get("d_corr_clip_frac", 0.0); d["undef"] = q.get("d_corr_undef_frac", 0.0)
        out[e] = d
    return out
SC = ["rel", "d", "avg_rel", "d_avg", "d_corr"]
rng = np.random.default_rng(2024); B = 2000
rows, fam_boot = [], {}
for nA in (4, 16):
    for m, s in conds:
        if f"{m}_seed{s}" in miss: rows.append(dict(model=m, seed=s, nA=nA, missing=True)); continue
        A, Bt = tab(m, s, nA), tab(m, s, 64)
        imgs = sorted(set.intersection(*[set(t[e].dropna(subset=["d_corr"]).index) for t in (A, Bt) for e in EXP]))
        allimg = len(A["Saliency"])
        Ma = {c: np.column_stack([A[e].loc[imgs, c].values for e in EXP]) for c in SC}
        Mb = {c: np.column_stack([Bt[e].loc[imgs, c].values for e in EXP]) for c in SC}
        r = dict(model=m, seed=s, nA=nA, missing=False, images=len(imgs), all_images=allimg,
                 clipA=float(np.mean([A[e].loc[imgs, "clip"].mean() for e in ("SmoothGrad", "GradientSHAP")])),
                 undefA_all=float(np.mean([A[e]["undef"].mean() for e in ("SmoothGrad", "GradientSHAP")])),
                 clipB=float(np.mean([Bt[e].loc[imgs, "clip"].mean() for e in ("SmoothGrad", "GradientSHAP")])))
        for c in SC:
            va, vb = Ma[c].mean(0), Mb[c].mean(0)
            r[f"tau_{c}"] = kendalltau(va, vb).statistic; r[f"top_{c}"] = int(va.argmin() == vb.argmin())
            r[f"ties_{c}"] = int(len(set(np.round(va, 12))) < 4 or len(set(np.round(vb, 12))) < 4)
            r[f"rank_{c}"] = "".join(str(int(k)) for k in np.argsort(np.argsort(va))) + "|" + "".join(str(int(k)) for k in np.argsort(np.argsort(vb)))
        bt = {c: np.empty(B) for c in SC}
        for b in range(B):
            i = rng.integers(0, len(imgs), len(imgs))
            for c in SC: bt[c][b] = kendalltau(Ma[c][i].mean(0), Mb[c][i].mean(0)).statistic
        r["nan_boot"] = int(sum(np.isnan(bt[c]).sum() for c in SC)); fam_boot[(m, s, nA)] = bt; rows.append(r)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "check_conditions.csv"), index=False)
res = {}
for nA in (4, 16):
    q = T[(T.nA == nA) & (~T.missing)]; keys = [(m, s, nA) for m, s in zip(q.model, q.seed)]
    res[f"n{nA}"] = dict(conditions=len(q), images_total=int(q.images.sum()), images_of=int(q.all_images.sum()),
                         clip_lab=float(q.clipA.mean()), clip_64=float(q.clipB.mean()), undef_rate=float(q.undefA_all.mean()),
                         nan_boot_replicates=int(q.nan_boot.sum()), ties=int(sum(q[f"ties_{c}"].sum() for c in SC)))
    for c in SC:
        pooled = np.mean([fam_boot[k][c] for k in keys], 0)
        res[f"n{nA}"][c] = dict(tau=float(q[f"tau_{c}"].mean()), top=float(q[f"top_{c}"].mean()), ci=np.percentile(pooled, [2.5, 97.5]).round(3).tolist())
    ps = {}
    for base in ("rel", "avg_rel", "d_avg"):
        diff = np.mean([fam_boot[k]["d_corr"] - fam_boot[k][base] for k in keys], 0)
        p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()) + 1 / B)
        ps[base] = dict(diff=float((q.tau_d_corr - q[f"tau_{base}"]).mean()), ci=np.percentile(diff, [2.5, 97.5]).round(3).tolist(), p=p)
    order = sorted(ps, key=lambda k: ps[k]["p"]); run = 0
    for j, k in enumerate(order): run = max(run, min(1, (len(order) - j) * ps[k]["p"])); ps[k]["p_holm"] = run
    res[f"n{nA}"]["contrasts"] = ps
# deterministic floor: Saliency-IG pair identical across labs for every score -> one of 6 pairs always concordant
res["note_deterministic_floor"] = "Saliency/IG values are identical in both labs (no budget); their pair is always concordant, so tau >= -2/3 by construction for every score."
json.dump(res, open(os.path.join(OUT, "check_summary.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
print(T[~T.missing][["model", "seed", "nA", "images", "tau_rel", "tau_avg_rel", "tau_d_avg", "tau_d_corr", "top_rel", "top_avg_rel", "top_d_avg", "top_d_corr", "rank_d_corr", "rank_avg_rel"]].to_string())
