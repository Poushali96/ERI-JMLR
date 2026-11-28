from pathlib import Path
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
d=pd.read_csv(P.parent/"eri_v7/d_reference_seed_results.csv"); refs=["black","gray","train_mean","image_mean"]; rows=[]
for (cor,method),g in d.groupby(["corruption","method"]):
 for baseline in ["input","raw","pred"]:
  arr=np.column_stack([g[f"{r}_eri_rho"]-g[f"{r}_{baseline}_rho"] for r in refs]); means=np.mean(arr,axis=0)
  rows.append(dict(corruption=cor,method=method,baseline=baseline,n_seeds=len(g),mean_coverage=g.common_coverage.mean(),**{r:means[i] for i,r in enumerate(refs)},worst_reference=means.min(),best_reference=means.max(),all_reference_seed_positive=int((arr>0).all()),positive_reference_means=int((means>0).sum())))
pd.DataFrame(rows).to_csv(P/"reference_contrast_audit.csv",index=False)
