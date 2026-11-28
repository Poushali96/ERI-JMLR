from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent
D=pd.concat([pd.read_csv(P/f'd_reference_{s}.csv.gz') for s in [31,32,33]],ignore_index=True)
M=pd.concat([pd.read_csv(P/f'm_checkpoint_{s}.csv.gz') for s in [31,32,33]],ignore_index=True)
assert len(D)==5184 and len(M)==82944
rows=[]
for (seed,corruption,method),g in D.groupby(['seed','corruption','method']):
 h=g[g.common];r=dict(seed=seed,corruption=corruption,method=method,n=len(h),coverage=g.admissible.mean(),common_coverage=g.common.mean(),reference_sd=h.reference_sd.mean(),reference_range=(h.reference_max-h.reference_min).mean())
 for ref in ['black','gray','train_mean','image_mean','marginal']:
  for metric in ['eri','raw','input','pred']:
   r[f'{ref}_{metric}_rho']=spearmanr(h[ref],h[metric]).statistic if len(h)>2 and h[ref].nunique()>1 and h[metric].nunique()>1 else np.nan
 rows.append(r)
x=pd.DataFrame(rows);x.to_csv(P/'d_reference_seed_results.csv',index=False);y=x.groupby(['corruption','method']).mean(numeric_only=True).drop(columns='seed').reset_index();y.to_csv(P/'d_reference_summary.csv',index=False)
print('D: IG');print(y[y.method=='IG'][['corruption','n','common_coverage','reference_sd','black_eri_rho','gray_eri_rho','train_mean_eri_rho','image_mean_eri_rho','marginal_eri_rho','marginal_input_rho','marginal_raw_rho','marginal_pred_rho']].round(3).to_string(index=False))
rows=[]
for keys in [['from_epoch','to_epoch','method','n','seed'],['from_epoch','to_epoch','method','n']]:
 rows=[]
 for k,g in M.groupby(keys):
  h=g[g.admissible];v=h[h.valid];r=dict(zip(keys,k),coverage=g.admissible.mean(),records=len(h),n_valid=len(v),valid=h.valid.mean(),clip=h['clip'].mean(),snr_median=h.snr.median(),snr_le_half=(h.snr<=.5).mean(),oracle_mean=h.oracle.mean())
  for target in ['oracle','finite']:
   for col in ['corrected','average','pooled']:
    err=v[col]-v[target];r[f'{target}_{col}_rmse']=np.sqrt((err**2).mean());r[f'{target}_{col}_bias']=err.mean()
  rows.append(r)
 df=pd.DataFrame(rows);df.to_csv(P/('m_checkpoint_seed_results.csv' if 'seed' in keys else 'm_checkpoint_summary.csv'),index=False)
print('M:');print(df[df.n.isin([50,500])][['from_epoch','to_epoch','method','n','coverage','valid','clip','oracle_mean','oracle_corrected_rmse','oracle_pooled_rmse']].round(4).to_string(index=False));print(pd.concat([pd.read_csv(P/f'dm_predictors_{s}.csv') for s in [31,32,33]]).round(4).to_string(index=False))
