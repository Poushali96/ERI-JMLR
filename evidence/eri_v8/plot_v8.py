from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; O=P.parent.parent/"source/figures_v8"; O.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
x=pd.read_csv(P/"official_shap_summary.csv"); fig,ax=plt.subplots(2,2,figsize=(8.8,5.8),layout="constrained")
for i,ds in enumerate(["Digits","WDBC"]):
 g=x[x.dataset==ds].sort_values("budget")
 for field,label in [("corrected_rmse","Corrected"),("averaged_rmse","Two-call average"),("pooled_rmse","Pooled refit")]:
  ax[0,i].plot(g.budget,g[field],marker="o",label=label)
 ax[0,i].set_title(ds); ax[0,i].set_ylabel("RMSE to finite-budget reference"); ax[0,i].legend(frameon=False,fontsize=8); ax[0,i].set_ylim(bottom=0)
 ax[1,i].plot(g.budget,100*g.clip_rate,marker="o",label="Clipped");ax[1,i].plot(g.budget,100*g.undefined_rate,marker="s",label="Undefined");ax[1,i].set_ylabel("Fraction (%)");ax[1,i].set_ylim(-2,100);ax[1,i].legend(frameon=False,fontsize=8)
 for a in ax[:,i]:a.set_xscale("log");a.set_xticks(g.budget,g.budget);a.set_xlabel("Samples per replicate");a.grid(alpha=.18)
fig.savefig(O/"official_kernelshap.pdf");plt.close(fig)
y=pd.read_csv(P/"reference_contrast_audit.csv");y=y[(y.method=="IG")&(y.baseline=="input")].sort_values("corruption");fig,ax=plt.subplots(figsize=(7,3.4),layout="constrained")
for i,row in enumerate(y.itertuples()):
 ax.plot([row.worst_reference,row.best_reference],[i,i],lw=2,color="0.45");ax.scatter([row.black,row.gray,row.train_mean,row.image_mean],[i]*4,s=25,zorder=3)
ax.axvline(0,color="0.3",ls="--");ax.set_yticks(range(len(y)),y.corruption);ax.set_xlabel("ERI-D minus input-distance Spearman correlation");ax.set_title("Reference-dependent evidence comparison (mean across three seeds)");ax.grid(axis="x",alpha=.15);fig.savefig(O/"reference_contrast.pdf");plt.close(fig)
