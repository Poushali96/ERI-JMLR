"""Descriptive audit of the locked v7 pilot; no tuning of primary thresholds."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
P=Path(__file__).resolve().parent
x=pd.read_csv(P/'pairs.csv.gz'); a=pd.read_csv(P/'adaptive.csv.gz')
assert len(x)==27648 and len(a)==6912
assert not x.duplicated(['dataset','seed','pair','repeat','method','n']).any()
assert not a.duplicated(['dataset','seed','pair','repeat','method']).any()
assert x.groupby(['dataset','seed','pair'])[['dp','js','same']].nunique().max().max()==1
assert np.array_equal(x.valid.to_numpy(),((x.M>0)&(x.Mp>0)).to_numpy())
assert x.loc[x.valid,'corrected'].between(0,2).all()
assert (x.groupby(['dataset','seed','pair','method']).oracle.nunique()==1).all()
BASE=['corrected','average','pooled','single']
idx=['dataset','seed','pair','repeat']
def accepted(d,p=.15,j=.03): return d.same & (d.dp<=p) & (d.js<=j)
def summarize(g):
 h=g[g.valid].dropna(subset=['corrected','average','pooled','single','oracle','finite'])
 r=dict(n_records=len(g),n_common=len(h),valid=g.valid.mean(),clip_all=g['clip'].mean(),clip_defined=g.loc[g.valid,'clip'].mean(),snr_median=g.snr.median(),snr_le_half=(g.snr<=.5).mean(),snr_q05=g.snr.quantile(.05),reference_map_mcse_mean=g.refse.mean(),finite_map_bias_mean=g.finite_map_bias.mean(),negative_N=(g.N<0).mean(),paired_N_signed_error=(g.N-g.raw_truth).mean())
 for target in ['finite','oracle']:
  for col in BASE:
   e=h[col]-h[target]; r[f'{target}_{col}_rmse']=np.sqrt(np.mean(e**2)); r[f'{target}_{col}_bias']=e.mean()
  for col in ['average','pooled','single']:
   e=g[col]-g[target]; r[f'{target}_{col}_all_rmse']=np.sqrt(np.mean(e**2))
 return r
primary=x[accepted(x)].copy()
for keys,name in [(['dataset','seed','method','n'],'seed_results'),(['dataset','method','n'],'dataset_summary'),(['method','n'],'summary')]:
 out=[]
 for k,g in primary.groupby(keys): out.append(dict(zip(keys,k),**summarize(g)))
 pd.DataFrame(out).to_csv(P/(name+'.csv'),index=False)
# Factorial grid; unique observations are denominators, not pair-method-repeat records.
# All methods and budgets evaluated on a common defined intersection, where possible.
thresholds=[]; rankrows=[]
for (dataset,seed),g in x.groupby(['dataset','seed']):
 pairs=g.drop_duplicates('pair')
 allcommon=g.groupby(['pair','repeat']).valid.all()
 common_keys=allcommon[allcommon].index
 common=g.set_index(['pair','repeat']).loc[common_keys].reset_index()
 for p in [.05,.10,.15,.20,.30]:
  for j in [.01,.02,.03,.05,.10]:
   q=pairs[accepted(pairs,p,j)]; h=common[accepted(common,p,j)]
   thresholds.append(dict(dataset=dataset,seed=seed,dp=p,jsd=j,candidate_pairs=len(pairs),same_class=int(pairs.same.sum()),accepted_pairs=len(q),coverage=len(q)/len(pairs),common_pair_repeats=len(h)//12,valid_rate=g[accepted(g,p,j)].valid.mean(),clip_rate=g[accepted(g,p,j)]['clip'].mean()))
   for n in [50,100,250,500]:
    now=h[h.n==n].groupby('method')[BASE+['oracle','finite']].mean()
    high=h[h.n==500].groupby('method')[BASE].mean()
    if len(now)!=3: continue
    for method in BASE:
     tau=kendalltau(now[method],high[method]).statistic
     or_tau=kendalltau(now[method],now.oracle).statistic
     fin_tau=kendalltau(now[method],now.finite).statistic
     rankrows.append(dict(dataset=dataset,seed=seed,dp=p,jsd=j,n=n,estimator=method,tau_to_500=tau,tau_to_asymptotic=or_tau,tau_to_finite=fin_tau,ranking=' < '.join(now[method].sort_values().index),oracle_ranking=' < '.join(now.oracle.sort_values().index),n_pairs=len(q)))
T=pd.DataFrame(thresholds); R=pd.DataFrame(rankrows);T.to_csv(P/'admissibility_coverage.csv',index=False); R.to_csv(P/'admissibility_rankings.csv',index=False)
T.groupby(['dp','jsd'])[['coverage','valid_rate','clip_rate']].mean().reset_index().to_csv(P/'admissibility_summary.csv',index=False)
R.groupby(['dp','jsd','n','estimator'])[['tau_to_500','tau_to_asymptotic','tau_to_finite']].mean().reset_index().to_csv(P/'admissibility_tau_summary.csv',index=False)
# Equal budget max; actual average cost differs; compare at common validity across policies.
# Each adaptive decision consumes two pilot calls, then independent report calls.
fixed=primary[primary.n.isin([100,250,500])].copy(); fixed['total_per_rep']=fixed.n; fixed['policy']='fixed_'+fixed.n.astype(str)
aa=a[accepted(a)].copy(); aa['policy']='adaptive'
cols=idx+['method','policy','total_per_rep','oracle','corrected','average','valid','clip']
z=pd.concat([fixed[cols],aa[cols]],ignore_index=True)
assert z.groupby(idx+['method']).size().eq(4).all()
common=z.groupby(idx+['method']).valid.transform('all'); z['common']=common
out=[]
for k,g in z.groupby(['dataset','method','policy']):
 h=g[g.common]; r=dict(zip(['dataset','method','policy'],k),records=len(g),common_records=len(h),mean_samples_per_rep=g.total_per_rep.mean(),mean_queries_per_endpoint=2*g.total_per_rep.mean()+(2 if k[1]=='KernelSHAP-style' else 0),valid=g.valid.mean(),clip=g['clip'].mean())
 for c in ['corrected','average']: r[c+'_rmse_oracle']=np.sqrt(((h[c]-h.oracle)**2).mean());r[c+'_bias_oracle']=(h[c]-h.oracle).mean()
 out.append(r)
pd.DataFrame(out).to_csv(P/'adaptive_summary.csv',index=False)
a.groupby(['dataset','method','n']).size().rename('records').reset_index().to_csv(P/'adaptive_allocation.csv',index=False)
print('Records:',len(x),'Primary:',len(primary),'unique candidate/accepted pairs:',x.drop_duplicates(['dataset','seed','pair']).shape[0],primary.drop_duplicates(['dataset','seed','pair']).shape[0]);print('Invalid total:',(~x.valid).sum())
print(pd.read_csv(P/'summary.csv')[['method','n','snr_median','snr_le_half','clip_all','finite_corrected_rmse','finite_average_rmse','finite_pooled_rmse','oracle_corrected_rmse','oracle_pooled_rmse']].round(4).to_string(index=False))
print(T.groupby(['dp','jsd']).coverage.mean().unstack().round(3));print(R[(R.dp==.15)&(R.jsd==.03)&(R.n==50)].groupby('estimator')[['tau_to_500','tau_to_asymptotic']].mean());print(pd.read_csv(P/'adaptive_summary.csv').round(4).to_string(index=False))
