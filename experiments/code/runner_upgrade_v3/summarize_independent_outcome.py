"""Analyze *new* independent model-intervention outcomes, no forged results.

- Exactly matched eligible pairs for ERI, raw and norm-relative baselines
- Validation images select numerical thresholds for a target review fraction
- Test images evaluate held-out capture, recall, precision and AUROC/AUPRC
- Paired image-level bootstrap; model seeds are fixed (3 seeds not a population CI)

Usage: python runner/summarize_independent_outcome.py --root results/intervention_v3
"""
from pathlib import Path
import argparse, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score

p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',default='results/intervention_v3/summary')
p.add_argument('--val-fraction',type=float,default=.30);p.add_argument('--review-fraction',type=float,default=.20)
p.add_argument('--bootstrap',type=int,default=400);p.add_argument('--seed',type=int,default=1107)
a=p.parse_args();R=Path(a.root);O=Path(a.out);O.mkdir(parents=True,exist_ok=True)
files=sorted(R.glob('seed*/*.csv'))
if not files:raise FileNotFoundError(f'No NEW intervention output CSV files in {R}; experiments not run yet.')
cols=['seed','explainer','img','sigma','draw','admissible','initially_patch_reliant','oracle_reliance_drop','raw','norm_relative','eri_directional']
allrows=[]
for f in files:
 d=pd.read_csv(f)
 if not set(cols)<=set(d):raise ValueError(f'missing columns {set(cols)-set(d)}: {f}')
 # Require exactly one record per image/draw/severity; cannot pool both sides of a split.
 if d.duplicated(['img','draw','sigma']).any():raise ValueError('duplicate pair identities '+str(f))
 allrows.append(d)
df=pd.concat(allrows,ignore_index=True)
df=df[(df.admissible==1)&(df.initially_patch_reliant==1)].copy()
if df.empty:raise RuntimeError('No eligible pairs; explicitly report zero coverage')
if df.groupby(['seed','explainer','sigma','img','draw']).size().max()!=1:raise ValueError('duplicate record after pooling')

rows=[];boot=[];rng=np.random.default_rng(a.seed)
for key,d in df.groupby(['seed','explainer','sigma']):
    mseed,method,sig=key
    # Partition by original image ID using a stable deterministic permutation;
    # all draws from the same image stay on one side. Seed specific.
    ids=np.sort(d.img.unique()); perm=np.random.default_rng(a.seed+int(mseed)*107).permutation(ids)
    cut=max(1,min(len(ids)-1,int(round(len(ids)*a.val_fraction)))) if len(ids)>1 else 0
    val=d[d.img.isin(perm[:cut])];test=d[d.img.isin(perm[cut:])]
    if len(val)==0 or len(test)==0:continue
    y=test.oracle_reliance_drop.to_numpy().astype(int)
    if len(np.unique(y))!=2:
        # AUROC/AUPRC require both labels; leave NaN and report prevalences.
        metric_possible=False
    else:metric_possible=True
    for score in ['eri_directional','norm_relative','raw']:
        threshold=float(val[score].quantile(1-a.review_fraction))
        flagged=(test[score]>=threshold).to_numpy()
        outcome=int(y.sum());hits=int(y[flagged].sum());review=int(flagged.sum())
        res={'seed':int(mseed),'explainer':method,'sigma':float(sig),'score':score,'train_images':len(val.img.unique()),
             'test_images':len(test.img.unique()),'test_pairs':len(test),'test_failures':outcome,
             'prevalence':float(y.mean()),'chosen_val_threshold':threshold,'review_fraction_actual':float(flagged.mean()),
             'failure_capture':hits/outcome if outcome else np.nan,
             'precision':hits/review if review else np.nan,
             'auroc':roc_auc_score(y,test[score]) if metric_possible else np.nan,
             'auprc':average_precision_score(y,test[score]) if outcome else np.nan}
        rows.append(res)
    # Bootstrap *paired* AUC difference conditional on the same trained model;
    # keep all perturbation draws for a sampled image in its cluster.
    if metric_possible and len(test.img.unique())>3:
        orig=np.sort(test.img.unique()); idx=pd.Categorical(test.img,categories=orig).codes
        vals=[]
        for b in range(a.bootstrap):
            counts=np.bincount(rng.integers(0,len(orig),size=len(orig)),minlength=len(orig))
            w=counts[idx]
            if (w[y==1].sum()<1) or (w[y==0].sum()<1):continue
            vals.append(roc_auc_score(y,test.eri_directional,sample_weight=w)-roc_auc_score(y,test.norm_relative,sample_weight=w))
        boot.append({'seed':mseed,'explainer':method,'sigma':sig,'auc_delta':roc_auc_score(y,test.eri_directional)-roc_auc_score(y,test.norm_relative),
          'ci_low':float(np.quantile(vals,.025)) if vals else np.nan,'ci_high':float(np.quantile(vals,.975)) if vals else np.nan,'bootstrap_valid':len(vals),'bootstrap_unit':'original image'})

ans=pd.DataFrame(rows);ans.to_csv(O/'heldout_intervention_score_comparison.csv',index=False)
pd.DataFrame(boot).to_csv(O/'per_model_image_cluster_bootstrap.csv',index=False)
summary=ans.groupby(['explainer','sigma','score'],dropna=False).agg(
    seeds=('seed','nunique'),mean_auroc=('auroc','mean'),mean_auprc=('auprc','mean'),
    mean_capture=('failure_capture','mean'),mean_reviewed=('review_fraction_actual','mean'),
    total_test_failures=('test_failures','sum')).reset_index()
summary.to_csv(O/'seed_stratified_summary.csv',index=False)
print(summary.to_string(index=False));print('Written:',O,'\nCaution: bootstrap intervals condition on trained models and source images.')
