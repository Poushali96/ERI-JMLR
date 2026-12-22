"""Compare ERI-S, Yeh sensitivity and Agarwal et al. relative stability on the
same CIFAR-10 draws (results/cifar/seed*/relstab_*.csv).

Per seed and score, explainers are ranked by a per-explainer summary
(mean for ERI Delta / AvgSens / MaxSens; median of log10 for the heavy-tailed
relative-stability scores; lower = more stable). Reported per score:
  rho_vs_ERI     Spearman correlation with the ERI-S ranking over the 6 real explainers
  top            most-stable real explainer (mode over seeds, with count)
  random_rank    rank of the Random control among the 7 (6 real + Random); 7 = least stable
  random_last    seeds in which Random is ranked least stable
Writes results/tables/relstab_summary.csv.
"""
import glob, os
import numpy as np
import pandas as pd
from scipy import stats

R = os.path.join(os.path.dirname(__file__), "..", "results")
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, "cifar", "seed*", "relstab_*.csv"))], ignore_index=True)
df = df[df.explainer != "Constant"]
REAL = ["Saliency", "GradxInput", "IG", "DeepLIFT", "GradientSHAP", "SmoothGrad"]
rs_cols = [c for c in df if c[:3] in ("RIS", "RRS", "ROS")]
scores = {"ERI-S ($\\Delta_S$)": ("delta_adm", "mean"), "AvgSens": ("avg_sens", "mean"), "MaxSens": ("max_sens", "mean")}
for c in rs_cols:
    m, tau = c.split("_"); scores[f"{m} ($\\tau$={tau})"] = (c, "medlog")


def summary(g, col, how):
    v = g[col].replace([np.inf, -np.inf], np.nan)
    if how == "mean": return v.mean()
    v = v[v > 0]
    return np.log10(v).median()


rows = []
for seed, gs in df.groupby("seed"):
    if set(REAL + ["Random"]) - set(gs.explainer):
        print(f"seed {seed}: incomplete, skipped"); continue
    per = {name: gs.groupby("explainer").apply(lambda g: summary(g, col, how)) for name, (col, how) in scores.items()}
    eri = per["ERI-S ($\\Delta_S$)"]
    for name, s in per.items():
        real = s.reindex(REAL)
        with7 = s.reindex(REAL + ["Random"])
        rows.append({"score": name, "seed": seed,
                     "rho_vs_ERI": stats.spearmanr(real, eri.reindex(REAL)).correlation,
                     "top": real.idxmin(), "random_rank": int(with7.rank().loc["Random"]),
                     "random_last": int(with7.rank().loc["Random"] == 7)})
r = pd.DataFrame(rows)
order = list(scores)
summ = r.groupby("score").agg(rho_vs_ERI=("rho_vs_ERI", "mean"),
                              top=("top", lambda x: f"{x.mode()[0]} ({(x == x.mode()[0]).sum()}/{len(x)})"),
                              random_rank=("random_rank", "mean"), random_last=("random_last", "sum"),
                              n_seeds=("seed", "nunique")).reindex(order)
os.makedirs(os.path.join(R, "tables"), exist_ok=True)
summ.to_csv(os.path.join(R, "tables", "relstab_summary.csv"))
r.to_csv(os.path.join(R, "tables", "relstab_per_seed.csv"), index=False)
pd.set_option("display.width", 200)
print(summ.round(2).to_string())
