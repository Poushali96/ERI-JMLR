"""Official KernelExplainer pilot: grouped mask game, finite-budget reference."""
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent

def dist(a,b):
    return np.linalg.norm(a/np.linalg.norm(a)-b/np.linalg.norm(b)) if min(np.linalg.norm(a),np.linalg.norm(b))>0 else np.nan

def main():
 rows=[]; coverage=[]
 for ds,data in [('Digits',load_digits()),('WDBC',load_breast_cancer())]:
  for seed in (83,84):
   tr,te=train_test_split(np.arange(len(data.target)),test_size=.3,stratify=data.target,random_state=seed)
   x=StandardScaler().fit(data.data[tr]).transform(data.data); rng=np.random.default_rng(seed)
   m=MLPClassifier(hidden_layer_sizes=(64,32),max_iter=300,early_stopping=True,random_state=seed).fit(x[tr],data.target[tr])
   ids=rng.choice(te,20,replace=False); a=x[ids]; b=a+rng.normal(0,.2,a.shape); p=m.predict_proba(a); q=m.predict_proba(b); c=p.argmax(1)
   ok=(c==q.argmax(1))&(abs(p[np.arange(20),c]-q[np.arange(20),c])<=.15)&(jensenshannon(p,q,axis=1)**2<=.03); ix=np.flatnonzero(ok)[:3]
   coverage.append(dict(dataset=ds,seed=seed,candidates=20,admissible=int(ok.sum()),evaluated=len(ix),accuracy=m.score(x[te],data.target[te])))
   group=np.empty(x.shape[1],int)
   for j,g in enumerate(np.array_split(np.arange(x.shape[1]),12)): group[g]=j
   for i in ix:
    count=[0]
    def make(v):
     def f(z):
      count[0]+=len(z);return m.predict_proba(np.asarray(z)[:,group]*v)[:,c[i]]
     return shap.KernelExplainer(f,np.zeros((1,12)))
    ea,eb=make(a[i]),make(b[i])
    def call(e,n):
     np.random.seed(int(rng.integers(0,2**31-1)))
     return np.asarray(e.shap_values(np.ones((1,12)),nsamples=n,l1_reg=0,silent=True)).reshape(-1)
    for n in (50,100,250):
     ra=np.array([call(ea,n) for _ in range(12)]);rb=np.array([call(eb,n) for _ in range(12)]);u,v=ra.mean(0),rb.mean(0); ref=dist(u,v)
     snr=min(u@u/(ra.var(0,ddof=1).sum()+1e-30),v@v/(rb.var(0,ddof=1).sum()+1e-30))
     for rep in range(4):
      start=count[0];g,h,j,k=call(ea,n),call(ea,n),call(eb,n),call(eb,n);qc=count[0]-start;mm=g@h;mp=j@k; valid=mm>0 and mp>0; cos=(g+h)@(j+k)/4/np.sqrt(mm*mp) if valid else np.nan; dc=np.sqrt(2-2*np.clip(cos,-1,1)); avg=dist((g+h)/2,(j+k)/2)
      start=count[0];pool=dist(call(ea,2*n),call(eb,2*n));qp=count[0]-start
      rows.append(dict(dataset=ds,seed=seed,pair=int(ids[i]),budget=n,repeat=rep,reference=ref,snr=snr,corrected=dc,defined=valid,clipped=valid and abs(cos)>1,averaged=avg,pooled=pool,queries_corrected=qc,queries_pooled=qp))
   print(ds,seed,len(ix),flush=True);pd.DataFrame(rows).to_csv(P/'official_shap_pairs.csv',index=False);pd.DataFrame(coverage).to_csv(P/'official_shap_predictors.csv',index=False)
 out=[]
 for (ds,n),g in pd.DataFrame(rows).groupby(['dataset','budget']):
  h=g[g.defined & np.isfinite(g.reference)&np.isfinite(g.averaged)&np.isfinite(g.pooled)]
  out.append(dict(dataset=ds,budget=n,records=len(g),common=len(h),snr_median=g.snr.median(),undefined_rate=1-g.defined.mean(),clip_rate=g.clipped.mean(),corrected_rmse=np.sqrt(np.mean((h.corrected-h.reference)**2)),averaged_rmse=np.sqrt(np.mean((h.averaged-h.reference)**2)),pooled_rmse=np.sqrt(np.mean((h.pooled-h.reference)**2)),corrected_queries=g.queries_corrected.mean(),pooled_queries=g.queries_pooled.mean()))
 pd.DataFrame(out).to_csv(P/'official_shap_summary.csv',index=False)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
