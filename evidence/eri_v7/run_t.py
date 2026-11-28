from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent; B=P.parent
ns={'__file__':str(B/'eri_window/run.py')};exec((B/'eri_window/run.py').read_text().split('with threadpool_limits(limits=1):')[0],ns)
load,grad,logit,admit=[ns[k] for k in ['load','grad','logit','admit']]
def sm(m,x,n,rng):
 a=np.zeros_like(x)
 for _ in range(n):a+=grad(m,x+rng.normal(0,.5,x.shape))
 return a/n
def fit(tr,F,sc,med):
 x=sc.transform(tr[F].fillna(med));y=(tr.delay.to_numpy()>100).astype(int);j=np.random.default_rng(2027).choice(len(x),min(6000,len(x)),replace=False);m=MLPClassifier(hidden_layer_sizes=(64,32),random_state=2027,batch_size=256,learning_rate_init=.001)
 for _ in range(16):m.partial_fit(x[j],y[j],classes=[0,1])
 return m
def bound(m):return np.prod([np.linalg.norm(w,ord=2) for w in m.coefs_])
def paths(q,B0,n):
 lam=1/(8*B0**4);c=4*B0**2;v=4*B0**4/n**2
 l=np.array([.125,.25,.5,1,2,4]);b=(l[:,None]/c)*q[None,:]-v*(np.expm1(l)-l)[:,None]/c**2
 g=np.array([.1,.25,.5,.75]);s=np.log1p(g[:,None]*np.sign(q)[None,:]);
 return {'Hoeffding':np.cumsum(lam*q-8*lam**2*B0**4),'Bennett mixture':logsumexp(np.cumsum(b,axis=1),axis=0)-np.log(len(l)),'Exact-law sign mixture':logsumexp(np.cumsum(s,axis=1),axis=0)-np.log(len(g))}
def run():
 rows=[]
 for name in ['NordicDat','CICV5G']:
  d,F=load(name);days=sorted(d.day.unique())
  for k in range(2,len(days)):
   tr=d[d.day<days[k-1]];tr2=d[d.day<days[k]];te=d[d.day==days[k]].head(1200);med=tr[F].median();sc=StandardScaler().fit(tr[F].fillna(med));m=fit(tr,F,sc,med);m2=fit(tr2,F,sc,med);z=sc.transform(te[F].fillna(med));p=np.clip(expit(logit(m,z)),1e-12,1-1e-12);q=np.clip(expit(logit(m2,z)),1e-12,1-1e-12);i=np.flatnonzero(admit(p,q));i=i[np.linspace(0,len(i)-1,min(384,len(i)),dtype=int)] if len(i) else i;z=z[i]
   if len(i)<16:continue
   B0=max(bound(m),bound(m2))
   for n in [4,16,64]:
    for seed in range(5):
     rng=np.random.default_rng(221000+1000*k+100*n+seed);d0=[sm(m,z,n,rng)-sm(m,z,n,rng) for _ in range(2)];d1=[sm(m2,z,n,rng)-sm(m,z,n,rng) for _ in range(2)];c0=np.sum(d0[0]*d0[1],axis=1);c1=np.sum(d1[0]*d1[1],axis=1)
     assert np.max(np.abs(c0))<=4*B0**2+1e-10 and np.max(np.abs(c1))<=4*B0**2+1e-10
     for kind,vals in [('null',c0),('update',c1)]:
      for detector,e in paths(vals,B0,n).items():
       crossings=np.flatnonzero(e>=np.log(20));rows.append(dict(dataset=name,day=days[k],budget=n,seed=seed,condition=kind,detector=detector,n=len(z),alarm=bool(len(crossings)),first_crossing=int(crossings[0]+1) if len(crossings) else np.nan,max_log_e=e.max(),final_log_e=e[-1],qmean=vals.mean(),positive=(vals>0).mean(),norm_bound=B0))
   pd.DataFrame(rows).to_csv(P/'t_sequential_results.csv',index=False);print(name,days[k],len(i),flush=True)
 r=pd.DataFrame(rows);r.groupby(['dataset','budget','condition','detector']).agg(paths=('alarm','size'),alarms=('alarm','sum'),alarm_rate=('alarm','mean'),median_first_crossing=('first_crossing','median'),mean_final_log_e=('final_log_e','mean'),mean_q=('qmean','mean'),mean_positive=('positive','mean')).reset_index().to_csv(P/'t_sequential_summary.csv',index=False)
if __name__=='__main__':
 with threadpool_limits(limits=1):run()
