import pathlib,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=pathlib.Path(__file__).parent;d=pd.read_csv(p/'summary.csv');fig,axs=plt.subplots(2,3,figsize=(10,5.8),layout='constrained')
for i,(name,b) in enumerate(d.groupby('dataset')):
 for j,(field,title) in enumerate([('bias','Signed error'),('rmse','RMSE'),('paired_auc','Null vs temporal AUROC')]):
  ax=axs[i,j]
  for m,g in b.groupby('method'):ax.plot(g.budget,g[field],marker='o',label=m.capitalize())
  ax.set_xscale('log',base=2);ax.set_xticks([4,16,64],labels=['4','16','64']);ax.set_xlabel('Samples per replicate');ax.set_title(name+': '+title,fontsize=10);ax.grid(alpha=.2)
  if field=='bias':ax.axhline(0,color='gray',lw=.8)
  if field=='paired_auc':ax.axhline(.5,color='gray',ls='--',lw=.8);ax.set_ylim(.45,1)
axs[0,0].legend(fontsize=8);fig.savefig(p.parent.parent/'source/figures_v6/self_noise.pdf')
