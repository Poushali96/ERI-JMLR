"""Independent aggregation and conditional block bootstrap from saved score rows."""
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'results'
s=pd.read_csv(p/'scores.csv'); r=pd.read_csv(p/'rankings.csv')
assert len(s)==1080 and len(r)==270 and not s.duplicated(['seed','block','budget','explainer','estimator']).any()
assert (s.n_inputs==128).all() and np.isfinite(s.estimate).all()
assert np.allclose(s.abs_error,abs(s.estimate-s.exact))
keys=['block','seed','budget','estimator']; names=['Saliency','IG','SG-sd0.1','SG-sd0.3']; pairs=list(itertools.combinations(range(4),2)); rows=[]
for k,g in s.groupby(keys):
    g=g.set_index('explainer').loc[names]; a=g.estimate.to_numpy(); b=g.exact.to_numpy()
    assert len(g)==4 and len(np.unique(b))==4
    rows.append(dict(zip(keys,k),wrong_pairs=sum((a[i]-a[j])*(b[i]-b[j])<0 for i,j in pairs),correct_winner=bool(np.argmin(a)==np.argmin(b)),ties=sum(a[i]==a[j] for i,j in pairs),mean_stochastic_abs_error=g.loc[names[2:]].abs_error.mean(),negative_num=int((g.num<0).sum()),undefined=int(g.estimate.isna().sum())))
x=pd.DataFrame(rows).set_index(keys).sort_index(); y=r.set_index(keys).sort_index(); assert np.allclose(x[y.columns].astype(float),y.astype(float))
q=x.groupby(['block','estimator']).mean_stochastic_abs_error.mean().unstack(); a=q.equal_compute_average.to_numpy(); b=q.cross_replicate_corrected.to_numpy(); z=np.random.default_rng(471234).integers(0,10,(10000,10)); red=1-b[z].mean(1)/a[z].mean(1); diff=(a-b)[z].mean(1)
out=dict(blocks=10,blocks_improved=int(sum(b<a)),error_difference=float(np.mean(a-b)),error_difference_ci=np.quantile(diff,[.025,.975]).tolist(),relative_error_reduction=float(1-b.mean()/a.mean()),relative_error_reduction_ci=np.quantile(red,[.025,.975]).tolist(),scope='Conditional on three fixed trained CNNs, input/neighbor sets, nested budgets and explanation configurations; resamples attribution block IDs only.')
(p/'verification.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
