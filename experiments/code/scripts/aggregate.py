"""Build all paper tables from the per-sample CSVs in results/.

Reporting rule: per-sample Delta_k(x) (admissible pairs only) -> per-sample
ERI_k(x) = 1/(1+Delta_k(x)) -> mean over samples within a seed -> mean and
95% t-interval over seeds. Coverage = share of admissible pairs.
Writes CSV + LaTeX to results/tables/. Works on partial results.

Usage: python scripts/aggregate.py
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(ROOT, "tables"); os.makedirs(OUT, exist_ok=True)
EXPL_ORDER = ["Saliency", "GradxInput", "IG", "DeepLIFT", "DeepSHAP", "GradientSHAP", "SmoothGrad",
              "FeatureAblation", "Random", "Constant"]


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (x.mean() if len(x) else np.nan), np.nan, len(x)
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)), len(x)


def read(pattern):
    fs = glob.glob(os.path.join(ROOT, pattern))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def seed_level(df, value, by, adm=None):
    """per-sample value (NaN = no admissible pair) -> per-seed mean ERI, Delta, coverage."""
    d = df.copy()
    if adm is not None:
        d["_cov"] = d[adm].astype(float); d.loc[~d[adm].astype(bool), value] = np.nan
    d["_eri"] = 1 / (1 + d[value])
    agg = d.groupby(by + ["seed"]).agg(delta=(value, "mean"), eri=("_eri", "mean"),
                                       **({"cov": ("_cov", "mean")} if adm is not None else {}))
    return agg.reset_index()


def summarize(sl, by, cols=("eri", "delta", "cov")):
    rows = []
    for k, g in sl.groupby(by):
        r = dict(zip(by, k if isinstance(k, tuple) else (k,)))
        for c in cols:
            if c in g: m, h, n = ci(g[c]); r[c] = m; r[c + "_ci"] = h; r["n_seeds"] = n
        rows.append(r)
    return pd.DataFrame(rows)


def per_sample_M(m):
    """ERI-M per sample: mean d over admissible adjacent-checkpoint pairs."""
    m = m.copy(); m["d_adm"] = np.where(m.admissible, m.d, np.nan)
    return m.groupby(["dataset", "explainer", "seed", "sample"]).agg(
        d=("d_adm", "mean"), cov=("admissible", "mean")).reset_index()


tables = {}

# ------------------------------------------------------------------ tabular
S = read("*/seed*/S.csv"); R = read("*/seed*/R.csv"); T = read("*/seed*/T.csv")
M = read("*/seed*/M.csv"); SUP = read("synth/seed*/support.csv"); MS = read("*/seed*/model_summary.csv")
parts = []
if len(S):
    s = S[S.sigma == 0.1].copy(); s["cov"] = s.n_adm / 8
    sl = s.groupby(["dataset", "explainer", "seed"]).apply(lambda g: pd.Series({
        "delta": g.delta_adm.mean(), "eri": (1 / (1 + g.delta_adm)).mean(), "cov": g["cov"].mean()})).reset_index()
    parts.append(summarize(sl, ["dataset", "explainer"]).assign(axis="S"))
if len(R):
    r = R[R.alpha == 0.5].groupby(["dataset", "explainer", "seed", "sample"]).apply(
        lambda g: pd.Series({"d": g.loc[g.admissible, "d_projected"].mean(), "cov": g.admissible.mean()})).reset_index()
    sl = r.groupby(["dataset", "explainer", "seed"]).apply(lambda g: pd.Series({
        "delta": g.d.mean(), "eri": (1 / (1 + g.d)).mean(), "cov": g["cov"].mean()})).reset_index()
    parts.append(summarize(sl, ["dataset", "explainer"]).assign(axis="R"))
if len(T):
    parts.append(summarize(seed_level(T, "d", ["dataset", "explainer"], adm="admissible"), ["dataset", "explainer"]).assign(axis="T"))
if len(M):
    pm = per_sample_M(M)
    sl = pm.groupby(["dataset", "explainer", "seed"]).apply(lambda g: pd.Series({
        "delta": g.d.mean(), "eri": (1 / (1 + g.d)).mean(), "cov": g["cov"].mean()})).reset_index()
    parts.append(summarize(sl, ["dataset", "explainer"]).assign(axis="M"))

# ------------------------------------------------------------------ CIFAR
CF = read("cifar/seed*/final_*.csv"); CM = read("cifar/seed*/modelevo_*.csv")
if len(CF):
    CF["dataset"] = "CIFAR-10"; CF["cov"] = CF.n_adm / CF.n_draws
    for ax, sel in [("S", CF["transform"] == "S_gauss_0.03"), ("D", CF["transform"].str.startswith("D_"))]:
        c = CF[sel]
        sl = c.groupby(["dataset", "explainer", "seed"]).apply(lambda g: pd.Series({
            "delta": g.delta_adm.mean(), "eri": (1 / (1 + g.delta_adm)).mean(), "cov": g["cov"].mean()})).reset_index()
        parts.append(summarize(sl, ["dataset", "explainer"]).assign(axis=ax))
if len(CM):
    CM["dataset"] = "CIFAR-10"; pm = per_sample_M(CM)
    sl = pm.groupby(["dataset", "explainer", "seed"]).apply(lambda g: pd.Series({
        "delta": g.d.mean(), "eri": (1 / (1 + g.d)).mean(), "cov": g["cov"].mean()})).reset_index()
    parts.append(summarize(sl, ["dataset", "explainer"]).assign(axis="M"))

if parts:
    main = pd.concat(parts, ignore_index=True)
    main.to_csv(os.path.join(OUT, "main_eri_long.csv"), index=False)
    fmt = lambda r: (f"{r.eri:.3f}" + (f"$\\pm${r.eri_ci:.3f}" if pd.notna(r.eri_ci) else "")
                     + f" ({100*r['cov']:.0f}\\%)")
    main["cell"] = main.apply(fmt, axis=1)
    wide = main.pivot_table(index=["dataset", "explainer"], columns="axis", values="cell", aggfunc="first")
    wide = wide.reindex(columns=[c for c in ["S", "R", "T", "M", "D"] if c in wide.columns])
    wide = wide.reset_index()
    wide["_o"] = wide.explainer.map({e: i for i, e in enumerate(EXPL_ORDER)})
    wide = wide.sort_values(["dataset", "_o"]).drop(columns="_o")
    wide.to_csv(os.path.join(OUT, "main_eri_table.csv"), index=False)
    with open(os.path.join(OUT, "main_eri_table.tex"), "w") as f:
        f.write("% ERI mean $\\pm$ 95% CI over seeds (admissible coverage). Generated by scripts/aggregate.py\n")
        f.write(wide.fillna("--").to_latex(index=False, escape=False))
    tables["main"] = wide

# ------------------------------------------------- ERI vs Yeh comparators
cmp_rows = []
src = []
if len(S): src.append(S[S.sigma == 0.1].assign(dataset=S.dataset))
if len(CF): src.append(CF[CF["transform"] == "S_gauss_0.03"])
for df in src:
    for (ds, seed), g in df[~df.explainer.isin(["Random", "Constant"])].groupby(["dataset", "seed"]):
        e = g.groupby("explainer").agg(delta=("delta_adm", "mean"), maxs=("max_sens", "mean"),
                                       avgs=("avg_sens", "mean"), self_noise=("self_noise", "mean"),
                                       attr_norm=("attr_norm", "mean"))
        rho_max = stats.spearmanr(e.delta, e.maxs).correlation
        rho_avg = stats.spearmanr(e.delta, e.avgs).correlation
        cmp_rows.append({"dataset": ds, "seed": seed, "spearman_ERI_vs_maxsens": rho_max,
                         "spearman_ERI_vs_avgsens": rho_avg,
                         "most_stable_by_ERI": e.delta.idxmin(), "most_stable_by_maxsens": e.maxs.idxmin(),
                         "least_stable_by_ERI": e.delta.idxmax(), "least_stable_by_maxsens": e.maxs.idxmax()})
if cmp_rows:
    cmp = pd.DataFrame(cmp_rows); cmp.to_csv(os.path.join(OUT, "eri_vs_sensitivity_per_seed.csv"), index=False)
    agg = cmp.groupby("dataset").agg(rho_max=("spearman_ERI_vs_maxsens", "mean"),
                                     rho_avg=("spearman_ERI_vs_avgsens", "mean"),
                                     top_ERI=("most_stable_by_ERI", lambda x: x.mode()[0]),
                                     top_maxsens=("most_stable_by_maxsens", lambda x: x.mode()[0]),
                                     agree_top=("most_stable_by_ERI", "size")).reset_index()
    agg["agree_top"] = cmp.groupby("dataset").apply(
        lambda g: (g.most_stable_by_ERI == g.most_stable_by_maxsens).mean()).values
    agg.to_csv(os.path.join(OUT, "eri_vs_sensitivity.csv"), index=False); tables["cmp"] = agg

# ------------------------------------------------- self-noise
sn = []
for df in src:
    sn.append(df.groupby(["dataset", "explainer", "seed"]).agg(self_noise=("self_noise", "mean"),
                                                               delta=("delta_adm", "mean")).reset_index())
if sn:
    sn = pd.concat(sn); sn = sn[sn.explainer.isin(["GradientSHAP", "SmoothGrad", "Random"])]
    sn = sn.groupby(["dataset", "explainer"])[["self_noise", "delta"]].mean().reset_index()
    sn["share_of_delta_from_self_noise"] = sn.self_noise / sn.delta
    sn.to_csv(os.path.join(OUT, "self_noise.csv"), index=False); tables["self_noise"] = sn

# ------------------------------------------------- synthetic: stability vs correctness
if len(SUP) and len(S):
    st = S[(S.dataset == "Synthetic") & (S.sigma == 0.1)].groupby(["explainer", "seed"]).delta_adm.mean()
    sp = SUP.groupby(["explainer", "seed"])[["support_mass", "top4_precision"]].mean()
    j = sp.join(st).reset_index().groupby("explainer")[["delta_adm", "support_mass", "top4_precision"]].mean()
    j["ERI_S"] = 1 / (1 + j.delta_adm)
    j.to_csv(os.path.join(OUT, "synthetic_stability_vs_support.csv")); tables["synthetic"] = j

# ------------------------------------------------- checkpoint selection (CIFAR)
CS = read("cifar/seed*/ckptsel_ep*_*.csv")
if len(CS) and "explainer" in CS:
    acc = read("cifar/seed*/ckptsel_ep*_accuracy.csv")
    ex = CS[CS.explainer.notna()]
    val = ex[ex.split == "val"].groupby(["seed", "explainer", "epoch"]).agg(
        val_delta=("delta_adm", "mean"), val_maxsens=("max_sens", "mean"), val_cov=("n_adm", "mean")).reset_index()
    tst = ex[ex.split == "test"].groupby(["seed", "explainer", "epoch"]).agg(
        test_D_delta=("delta_adm", "mean"), test_D_cov=("n_adm", "mean")).reset_index()
    j = val.merge(tst, on=["seed", "explainer", "epoch"]).merge(acc, on=["seed", "epoch"], how="left")
    j.to_csv(os.path.join(OUT, "ckptsel_long.csv"), index=False)
    # Decision rule: candidates are checkpoints within TIE of the best validation
    # accuracy (per seed). Each criterion picks one candidate using validation data
    # only; the outcome is held-out test ERI-D Delta (lower = more stable under
    # shifts no criterion saw). "unconstrained" shows what stability alone picks.
    TIE = 0.005
    rows = []
    for (seed, e), g in j.groupby(["seed", "explainer"]):
        if e in ("Random", "Constant") or "val_acc" not in g: continue
        cand = g[g.val_acc >= g.val_acc.max() - TIE]
        if len(cand) < 2: continue
        oracle = cand.test_D_delta.min()
        pick = {"val_acc": cand.loc[cand.val_acc.idxmax()],
                "max_sens": cand.loc[cand.val_maxsens.idxmin()],
                "ERI_S": cand.loc[cand.val_delta.idxmin()],
                "ERI_S_unconstrained": g.loc[g.val_delta.idxmin()],
                "max_sens_unconstrained": g.loc[g.val_maxsens.idxmin()]}
        for k, rr in pick.items():
            rows.append({"seed": seed, "explainer": e, "criterion": k, "n_candidates": len(cand),
                         "epoch": int(rr.epoch), "test_D_delta": rr.test_D_delta,
                         "regret_vs_oracle": rr.test_D_delta - oracle, "test_acc": rr.test_acc})
        rows.append({"seed": seed, "explainer": e, "criterion": "random_candidate", "n_candidates": len(cand),
                     "epoch": -1, "test_D_delta": cand.test_D_delta.mean(),
                     "regret_vs_oracle": cand.test_D_delta.mean() - oracle, "test_acc": cand.test_acc.mean()})
    if rows:
        sel = pd.DataFrame(rows); sel.to_csv(os.path.join(OUT, "ckptsel_choices.csv"), index=False)
        s2 = sel.groupby(["criterion"])[["regret_vs_oracle", "test_D_delta", "test_acc", "n_candidates"]].mean()
        s2["n_seed_explainer"] = sel.groupby("criterion").size()
        agree = sel.pivot_table(index=["seed", "explainer"], columns="criterion", values="epoch")
        s2.loc["ERI_S", "same_pick_as_max_sens"] = (agree["ERI_S"] == agree["max_sens"]).mean()
        s2.to_csv(os.path.join(OUT, "ckptsel_summary.csv")); tables["ckptsel"] = s2

# ------------------------------------------------- model quality
if len(MS):
    q = MS.groupby("dataset")[["test_acc", "val_acc"]].agg(["mean", "std", "count"])
    q.to_csv(os.path.join(OUT, "model_quality_tabular.csv")); tables["quality"] = q

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
for k, v in tables.items():
    print(f"\n===== {k}\n{v.to_string() if hasattr(v, 'to_string') else v}")
