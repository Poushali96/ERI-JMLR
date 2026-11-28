"""Follow-up: measured-outcome retraining, known same-model null, fresh SmoothGrad replicates.
No deployment update logs. Design fixed before execution: 384 admissible same-input rows/day,
13 forward splits, n=4,16,64, five explainer seeds, 16 disjoint rows per block.
Compare matched compute point and block means; bounded e-process under true same-model null.
"""
import pathlib, numpy as np,pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
P=pathlib.Path(__file__).resolve().parent;B=P.parent
ns={'__file__':str(B/'eri_window/run.py')};exec((B/'eri_window/run.py').read_text().split('with threadpool_limits(limits=1):')[0],ns)
load,grad,logit,admit=[ns[k] for k in ['load','grad','logit','admit']]
def sm(m,x,n,rng):
 a=np.zeros_like(x)
 for _ in range(n):a+=grad(m,x+rng.normal(0,.5,x.shape))
 return a/n
def sq(x):return np.sum(x*x,axis=1)
def fit(tr,F,sc,med):
 x=sc.transform(tr[F].fillna(med));y=(tr.delay.to_numpy()>100).astype(int);j=np.random.default_rng(2027).choice(len(x),min(6000,len(x)),replace=False);m=MLPClassifier(hidden_layer_sizes=(64,32),random_state=2027,batch_size=256,learning_rate_init=.001)
 for _ in range(16):m.partial_fit(x[j],y[j],classes=[0,1])
 return m
def bound(m):return np.prod([np.linalg.norm(w,ord=2) for w in m.coefs_])
def auc(a,b):return roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b])
def block(a):return a[:len(a)//16*16].reshape(-1,16).mean(axis=1)
rows=[];aud=[]
with threadpool_limits(limits=1):
 for name in ['NordicDat','CICV5G']:
  d,F=load(name);days=sorted(d.day.unique())
  for k in range(2,len(days)):
   tr=d[d.day<days[k-1]];tr2=d[d.day<days[k]];te=d[d.day==days[k]].head(1200);med=tr[F].median();sc=StandardScaler().fit(tr[F].fillna(med));m=fit(tr,F,sc,med);m2=fit(tr2,F,sc,med);z=sc.transform(te[F].fillna(med));p=np.clip(expit(logit(m,z)),1e-12,1-1e-12);q=np.clip(expit(logit(m2,z)),1e-12,1-1e-12);i=np.flatnonzero(admit(p,q));i=i[np.linspace(0,len(i)-1,min(384,len(i)),dtype=int)] if len(i) else i;z=z[i]
   if len(i)<16:continue
   rng=np.random.default_rng(8900+k);ref=sq(sm(m2,z,512,rng)-sm(m,z,512,rng));ref2=sq(sm(m2,z,512,rng)-sm(m,z,512,rng));B0=max(bound(m),bound(m2));lam=1/(8*B0**4) # fixed before seeing explainer draws; not tuned, loose
   aud.append(dict(dataset=name,day=days[k],n=len(i),norm_bound=B0,reference_mean=ref.mean(),reference_disagreement=np.mean(abs(ref-ref2)),admissible_coverage=len(np.flatnonzero(admit(p,q)))/len(p),old_auc=roc_auc_score(te.delay>100,p) if (te.delay>100).nunique()>1 else np.nan,new_auc=roc_auc_score(te.delay>100,q) if (te.delay>100).nunique()>1 else np.nan))
   for n in [4,16,64]:
    for seed in range(5):
     rng=np.random.default_rng(221000+1000*k+100*n+seed);d0=[sm(m,z,n,rng)-sm(m,z,n,rng) for _ in range(2)];d1=[sm(m2,z,n,rng)-sm(m,z,n,rng) for _ in range(2)];c0=np.sum(d0[0]*d0[1],axis=1);c1=np.sum(d1[0]*d1[1],axis=1);a0=sq((d0[0]+d0[1])/2);a1=sq((d1[0]+d1[1])/2)
     for method,null,alt in [('corrected',c0,c1),('averaged',a0,a1)]:
      rows.append(dict(dataset=name,day=days[k],budget=n,seed=seed,method=method,n=len(i),bias=(alt-ref).mean(),rmse=np.sqrt(np.mean((alt-ref)**2)),null_mean=null.mean(),auc=auc(null,alt),block_auc=auc(block(null),block(alt)),negative_fraction=(alt<0).mean(),null_alarm=bool(np.max(np.cumsum(lam*null-8*lam**2*B0**4))>=np.log(20)) if method=='corrected' else np.nan,update_alarm=bool(np.max(np.cumsum(lam*alt-8*lam**2*B0**4))>=np.log(20)) if method=='corrected' else np.nan))
   pd.DataFrame(rows).to_csv(P/'update_results.csv',index=False);pd.DataFrame(aud).to_csv(P/'update_audit.csv',index=False);print(name,days[k],len(i),flush=True)
r=pd.DataFrame(rows);r.groupby(['dataset','budget','method'])[['bias','rmse','null_mean','auc','block_auc','negative_fraction','null_alarm','update_alarm']].mean().to_csv(P/'update_summary.csv')
