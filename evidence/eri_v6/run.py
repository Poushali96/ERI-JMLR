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
def sq(a):return np.sum(a*a,axis=1)
rows=[]; daily=[]
with threadpool_limits(limits=1):
 for name in ['NordicDat','CICV5G']:
  d,F=load(name);days=sorted(d.day.unique())
  for k in range(2,len(days)):
   tr=d[d.day<days[k-1]];te=d[d.day==days[k]].head(1200);med=tr[F].median();sc=StandardScaler().fit(tr[F].fillna(med));x=sc.transform(tr[F].fillna(med));z=sc.transform(te[F].fillna(med));y=(tr.delay.to_numpy()>100).astype(int);j=np.random.default_rng(2027).choice(len(x),min(6000,len(x)),replace=False);m=MLPClassifier(hidden_layer_sizes=(64,32),random_state=2027,batch_size=256,learning_rate_init=.001)
   for _ in range(16):m.partial_fit(x[j],y[j],classes=[0,1])
   p=np.clip(expit(logit(m,z)),1e-12,1-1e-12);s=te.session.to_numpy();t=te.timestamp.to_numpy();i=np.arange(1,len(z));i=i[(s[i]==s[i-1])&(t[i]>=t[i-1])&(t[i]-t[i-1]<=5)];i=i[admit(p[i],p[i-1])];i=i[np.linspace(0,len(i)-1,min(384,len(i)),dtype=int)] if len(i) else i
   if not len(i):continue
   a=z[i];b=z[i-1];rng=np.random.default_rng(8000+k);mu0=sm(m,a,512,rng);mu1=sm(m,b,512,rng);truth=sq(mu0-mu1);truth2=sq(sm(m,a,512,rng)-sm(m,b,512,rng));daily.append(dict(dataset=name,day=days[k],pairs=len(i),reference_disagreement=np.mean(abs(truth-truth2)),reference_mean=truth.mean(),predictor_auc=roc_auc_score(te.delay>100,p) if (te.delay>100).nunique()>1 else np.nan))
   for n in [4,16,64]:
    for seed in range(5):
     rng=np.random.default_rng(100000+1000*k+seed+n*100);g=[sm(m,a,n,rng),sm(m,a,n,rng)];h=[sm(m,b,n,rng),sm(m,b,n,rng)];v,w=g[0]-h[0],g[1]-h[1];cor=np.sum(v*w,axis=1);avg=sq((v+w)/2);null1=sm(m,a,n,rng)-sm(m,a,n,rng);null2=sm(m,a,n,rng)-sm(m,a,n,rng);nc=np.sum(null1*null2,axis=1);na=sq((null1+null2)/2)
     for method,est,nul in [('corrected',cor,nc),('averaged',avg,na)]:
      rows.append(dict(dataset=name,day=days[k],budget=n,seed=seed,method=method,n=len(i),bias=np.mean(est-truth),mae=np.mean(abs(est-truth)),rmse=np.sqrt(np.mean((est-truth)**2)),null_mean=nul.mean(),null_mae=np.mean(abs(nul)),negative_fraction=(est<0).mean(),paired_auc=roc_auc_score(np.r_[np.zeros(len(i)),np.ones(len(i))],np.r_[nul,est])))
   pd.DataFrame(rows).to_csv(P/'results.csv',index=False);pd.DataFrame(daily).to_csv(P/'audit.csv',index=False);print(name,days[k],len(i),flush=True)
r=pd.DataFrame(rows);r.groupby(['dataset','budget','method'])[['bias','mae','rmse','null_mean','null_mae','negative_fraction','paired_auc']].mean().to_csv(P/'summary.csv')
