from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;OUT=P.parent.parent/'source'/'figures_v7';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
methods=['KernelSHAP-style','LIME-style','RISE-style']; names=['KernelSHAP-style','LIME-style','RISE-style'];C=['#0072B2','#D55E00','#009E73'];B='#606872'
x=pd.read_csv(P/'summary.csv');fig,ax=plt.subplots(2,3,figsize=(10,5.8),layout='constrained')
for i,m in enumerate(methods):
 g=x[x.method==m].sort_values('n');a=ax[0,i]
 for k,label,ls,cl in [('finite_corrected_rmse','Corrected','-',C[0]),('finite_average_rmse','Average','--',C[1]),('finite_pooled_rmse','Pooled refit',':',B)]:a.plot(g.n,g[k],ls,marker='o',label=label,color=cl,linewidth=1.8,markersize=4)
 a.set_title(names[i]);a.set_xscale('log');a.set_xticks(g.n,g.n);a.set_xlabel('Samples per replicate');a.set_ylim(bottom=0);a.grid(alpha=.16)
 if i==0:a.set_ylabel('RMSE to finite-call mean')
 if i==0:a.legend(frameon=False)
 a=ax[1,i];a.plot(g.n,100*g.clip_all,'o-',color=C[0],label='Clipping');a.plot(g.n,100*(1-g.valid),'s--',color=C[1],label='Undefined');a.set_xscale('log');a.set_xticks(g.n,g.n);a.set_ylim(-2,100);a.set_xlabel('Samples per replicate');a.grid(alpha=.16)
 if i==0:a.set_ylabel('Failure fraction (%)');a.legend(frameon=False)
fig.savefig(OUT/'blackbox.pdf');plt.close(fig)
# Coverage and rank reproducibility for every grid cell, common method/budget valid subset within each cell.
a=pd.read_csv(P/'admissibility_summary.csv');r=pd.read_csv(P/'admissibility_tau_summary.csv');fig,ax=plt.subplots(1,3,figsize=(10.3,3.4),layout='constrained')
for i,(df,val,title,vmin,vmax) in enumerate([(a,'coverage','Admissibility coverage',0.6,1),(r[(r.n==50)&(r.estimator=='corrected')],'tau_to_500','Corrected: cross-budget rank',-1,1),(r[(r.n==50)&(r.estimator=='pooled')],'tau_to_500','Pooled: cross-budget rank',-1,1)]):
 tab=df.pivot(index='dp',columns='jsd',values=val);im=ax[i].imshow(tab.values,aspect='auto',cmap='viridis',vmin=vmin,vmax=vmax);ax[i].set_title(title);ax[i].set_xticks(range(5),[f'{z:.2f}' for z in tab.columns]);ax[i].set_yticks(range(5),[f'{z:.2f}' for z in tab.index]);ax[i].set_xlabel('JSD threshold (nats)');
 if i==0:ax[i].set_ylabel('Class-probability threshold')
 for j in range(5):
  for k in range(5):
   v=tab.iloc[j,k];ax[i].text(k,j,f'{v:.2f}',ha='center',va='center',fontsize=8,color='black' if (v-vmin)/(vmax-vmin)>.67 else 'white')
 from matplotlib.patches import Rectangle
 ax[i].add_patch(Rectangle((1.5,1.5),1,1,fill=False,edgecolor='#D55E00',linewidth=2));
fig.savefig(OUT/'admissibility.pdf');plt.close(fig)
# Independent pilot allocation vs fixed, same maximum queries but different actual mean queries.
a=pd.read_csv(P/'adaptive_summary.csv');fig,ax=plt.subplots(2,3,figsize=(10,5.7),layout='constrained')
for i,d in enumerate(['Digits','WDBC']):
 for j,m in enumerate(methods):
  g=a[(a.dataset==d)&(a.method==m)];h=g[g.policy!='adaptive'].sort_values('mean_queries_per_endpoint');s=g[g.policy=='adaptive'];b=ax[i,j];b.plot(h.mean_queries_per_endpoint,h.corrected_rmse_oracle,'o-',label='Fixed correction',color=C[0]);b.plot(h.mean_queries_per_endpoint,h.average_rmse_oracle,'s--',label='Fixed average',color=B);b.scatter(s.mean_queries_per_endpoint,s.corrected_rmse_oracle,marker='D',s=48,label='Adaptive correction',color=C[1],zorder=5);b.set_title(f'{d}: {m}');b.set_xlabel('Queries per endpoint');b.set_ylim(bottom=0);b.grid(alpha=.15)
  if j==0:b.set_ylabel('RMSE to asymptotic map')
  if i==0 and j==0:b.legend(frameon=False,fontsize=7)
fig.savefig(OUT/'adaptive.pdf');plt.close(fig)
# Distribution-evidence reference sensitivity and checkpoint clipping.
d=pd.read_csv(P/'d_reference_summary.csv');d=d[d.method=='IG'].set_index('corruption').loc[['Gaussian','Brightness','Contrast','Blur','Occlusion','Salt-pepper']].reset_index();fig,ax=plt.subplots(2,1,figsize=(8.7,6.2),layout='constrained');k=np.arange(len(d));w=.22
for i,(col,lab,c) in enumerate([('marginal_eri_rho','Directional',C[0]),('marginal_input_rho','Input distance',B),('marginal_raw_rho','Raw attribution',C[1])]):ax[0].bar(k+(i-1)*w,d[col],width=w,label=lab,color=c)
ax[0].set_xticks(k,d.corruption);ax[0].set_ylabel('Spearman correlation');ax[0].set_ylim(0,1.05);ax[0].set_title('Marginalized evidence: IG, six controlled corruptions');ax[0].legend(frameon=False,ncol=3);ax[0].grid(axis='y',alpha=.15)
refs=['black','gray','train_mean','image_mean'];lab=['Black','Gray','Training mean','Image mean'];w=.19
for i,(ref,l) in enumerate(zip(refs,lab)):ax[1].bar(k+(i-1.5)*w,d[ref+'_eri_rho'],width=w,label=l,color=[C[0],C[1],C[2],B][i]);
ax[1].axhline(0,color='black',linewidth=.6);ax[1].set_ylim(-.4,1.05);ax[1].set_xticks(k,d.corruption);ax[1].set_ylabel('Spearman correlation');ax[1].set_title('Reference-specific evidence outcomes');ax[1].legend(frameon=False,ncol=4);ax[1].grid(axis='y',alpha=.15);fig.savefig(OUT/'reference_sensitivity.pdf');plt.close(fig)
m=pd.read_csv(P/'m_checkpoint_summary.csv');fig,ax=plt.subplots(1,3,figsize=(10,3.25),layout='constrained')
for i,method in enumerate(methods):
 for j,(a,b) in enumerate([(20,40),(40,80),(80,80)]):
  h=m[(m.method==method)&(m.from_epoch==a)&(m.to_epoch==b)].sort_values('n');ax[i].plot(h.n,h['clip']*100,'o-',color=C[j],label=f'{a} to {b}',markersize=4)
 ax[i].set_title(method);ax[i].set_xscale('log');ax[i].set_xticks([50,100,250,500],[50,100,250,500]);ax[i].set_ylim(0,100);ax[i].set_xlabel('Samples per replicate');ax[i].grid(alpha=.15)
 if i==0:ax[i].set_ylabel('Clipped (%)');ax[i].legend(frameon=False)
fig.savefig(OUT/'checkpoint_clipping.pdf');plt.close(fig)
r=pd.read_csv(P/'r_alignment_results.csv');r=r[r.method=='IG'];fig,ax=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
for i,(key,lab) in enumerate([('top1','Top pair'),('top2','Second pair'),('low_corr','Low correlation')]):
 h=r[r.kind==key];ax[0].scatter(abs(h.correlation),h.prediction_mae,label=lab,color=C[i],s=36);ax[1].scatter(h.ordinary,h.correct,label=lab,color=C[i],s=36)
ax[0].axhline(.05,color=B,ls='--',linewidth=1);ax[0].set_xlabel('Training |correlation|');ax[0].set_ylabel('Mean probability disagreement');ax[0].set_title('Correlation is not equivalence');ax[0].legend(frameon=False,fontsize=8);ax[1].plot([.6,1.3],[.6,1.3],color=B,ls='--');ax[1].set_xlim(.6,1.3);ax[1].set_ylim(.6,1.3);ax[1].set_xlabel('Ordinary distance');ax[1].set_ylabel('Declared merge distance');ax[1].set_title('Alignment, not equivalence');fig.savefig(OUT/'redundancy_stress.pdf');plt.close(fig)
# Exact-law detector and general mean-null bounds: distinct null hypotheses.
t=pd.read_csv(P/'t_sequential_summary.csv',keep_default_na=False);fig,ax=plt.subplots(1,2,figsize=(8.8,3.4),layout='constrained');names=['Hoeffding','Bennett mixture','Exact-law sign mixture'];labs=['Hoeffding','Bennett','Exact-law sign'];col=[B,C[0],C[2]];k=np.arange(3)
for j,kind in enumerate(['update','null']):
 for i,budget in enumerate([4,16,64]):
  h=t[(t.budget==budget)&(t.condition==kind)].groupby('detector')[['alarms','paths']].sum().reindex(names);ax[j].bar(k+(i-1)*.23,h.alarms/h.paths*100,width=.22,label=f'n={budget}',color=col[i])
 ax[j].set_title('Scheduled model updates' if j==0 else 'Unchanged model controls');ax[j].set_xticks(k,labs,rotation=12);ax[j].set_ylim(0,106);ax[j].set_ylabel('Alarm paths (%)');ax[j].grid(axis='y',alpha=.15)
 if j==0:ax[j].legend(frameon=False,ncol=3,fontsize=8)
fig.savefig(OUT/'sequential_detection.pdf');plt.close(fig)
