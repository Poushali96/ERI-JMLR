import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import expit,logit,logsumexp,gammaln
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
P=Path(__file__).resolve().parent
w=pd.read_csv(P/'windows.csv.gz'); keys=['day','branch','session','segment']; families={'conventional':['input','pred','raw','mag','archive_raw','radius'],'directional':['direction','archive_direction','radius']}; rows=[];preds=[]
clip=lambda p:np.clip(p,1e-6,1-1e-6)
def model(tr,te,cols,target):
 if tr[target].nunique()<2:return np.full(len(te),clip(tr[target].mean()))
 m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000));m.fit(tr[cols],tr[target]);return m.predict_proba(te[cols])[:,1]
def trans(a,target):
 a=a.sort_values(keys+['window']); same=(a[keys]==a[keys].shift()).all(axis=1)&(a.window==a.window.shift()+1);x=a[target].shift()[same];y=a[target][same];return np.array([(1+y[x==j].sum())/(2+(x==j).sum()) for j in [0,1]])
def filter_(te,p,pi,T):
 vals=[];los=[];his=[];prev=None;s=pi;lo=hi=pi
 for r,z in zip(te.itertuples(),p):
  key=tuple(getattr(r,k) for k in keys); reset=prev is None or key!=prev[0] or r.window!=prev[1]+1
  if reset:s=lo=hi=pi
  q=(1-s)*T[0]+s*T[1];lr=logit(clip(z))-logit(clip(pi));s=expit(logit(clip(q))+lr)
  tl=np.clip(T-.1,0,1);th=np.clip(T+.1,0,1);ql=min((1-x)*tl[0]+x*tl[1] for x in [lo,hi]);qh=max((1-x)*th[0]+x*th[1] for x in [lo,hi]);lo=expit(logit(ql)+lr-.5) if ql>0 else 0.;hi=expit(logit(qh)+lr+.5) if qh<1 else 1.
  vals.append(s);los.append(lo);his.append(hi);prev=(key,r.window)
 return np.array(vals),np.array(los),np.array(his)
def sequential(te,z):
 out=[];prev=None
 for r,x in zip(te.itertuples(),z):
  key=tuple(getattr(r,k) for k in keys);reset=prev is None or key!=prev[0] or r.window!=prev[1]+1
  if reset:ew=0.;cu=0.;lp=np.array([0.]);mu=np.array([0.]);kap=np.array([1.]);al=np.array([2.]);be=np.array([1.])
  ew=.8*ew+.2*x;cu=max(0,cu+x-.5)
  # predictive density for each run length, then hazard/growth update
  df=2*al;scale2=be*(kap+1)/(al*kap);pred=gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(df*np.pi*scale2)-(df+1)/2*np.log1p((x-mu)**2/(df*scale2))
  joint=lp+pred;lp=np.r_[logsumexp(joint)+np.log(.05),joint+np.log(.95)];lp-=logsumexp(lp)
  be=np.r_[1.,be+kap*(x-mu)**2/(2*(kap+1))];mu=np.r_[0.,(kap*mu+x)/(kap+1)];kap=np.r_[1.,kap+1];al=np.r_[2.,al+.5]
  out.append((ew,cu,np.exp(lp[:3]).sum()));prev=(key,r.window)
 return np.array(out)
for dataset,b in w.groupby('dataset'):
 days=sorted(b.day.unique())
 for k in range(2,len(days)):
  for task,target in [('recognition','label'),('forecast','next_label')]:
   a=b[b.prev_window==b.window-1].copy()
   if task=='forecast':a=a[a.next_window==a.window+1]
   tr=a[a.day<days[k]];te=a[a.day==days[k]].sort_values(keys+['window']);last=tr[tr.day==days[k-1]];old=tr[tr.day<days[k-1]]
   if len(te)==0 or len(last)==0 or len(old)==0 or tr[target].nunique()<2:continue
   y=te[target].astype(int).to_numpy()
   def score(method,p,prob=True,lo=None,hi=None):
    p=np.asarray(p);rows.append(dict(dataset=dataset,day=days[k],task=task,method=method,n=len(y),positives=y.sum(),auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,ap=average_precision_score(y,p) if len(np.unique(y))==2 else np.nan,brier=brier_score_loss(y,p) if prob else np.nan,logloss=log_loss(y,clip(p),labels=[0,1]) if prob else np.nan,interval_width=np.mean(hi-lo) if lo is not None else np.nan,decisive=np.mean((lo>.5)|(hi<=.5)) if lo is not None else np.nan));preds.append(te[keys+['window']].assign(dataset=dataset,task=task,method=method,label=y,score=p,lo=lo,hi=hi))
   score('prevalence',np.full(len(y),clip(tr[target].mean())))
   for fam,fs in families.items():
    cols=[f+'_'+s for f in fs for s in ['mean','max']];cols +=[f+'_'+s+'_prev' for f in fs for s in ['mean','max']]+[f+'_diff' for f in fs]
    p=model(tr,te,cols,target);score(fam+'_expanding',p);score(fam+'_rolling',model(last,te,cols,target))
    # intercept recalibration on prior day, fixed base trained before it
    pc=model(old,last,cols,target);pt=model(old,te,cols,target);l=logit(clip(pc)); yy=last[target].to_numpy();inter=0.
    for _ in range(30):
     v=expit(l+inter);step=(np.sum(v-yy)+inter)/(np.sum(v*(1-v))+1);inter-=step
     if abs(step)<1e-8:break
    score(fam+'_delayed_calibration',expit(logit(clip(pt))+inter))
    pi=clip(tr[target].mean());T=trans(tr,target)
    for typ,tt in [('fixed',T),('adaptive',trans(last,target))]:
     pp,lo,hi=filter_(te,p,pi,tt);score(fam+'_markov_'+typ,pp,True,lo,hi)
    ztrain=logit(clip(model(tr,tr,cols,target)));z=(logit(clip(p))-ztrain.mean())/max(ztrain.std(),1e-6)
    seq=sequential(te,z)
    for j,m in enumerate(['ewma','cusum','bocpd']):score(fam+'_'+m,seq[:,j],False)
r=pd.DataFrame(rows);r.to_csv(P/'day_results.csv',index=False);pd.concat(preds).to_csv(P/'predictions.csv.gz',index=False);s=r.groupby(['dataset','task','method'])[['auc','ap','brier','logloss','interval_width','decisive']].mean();s.to_csv(P/'summary.csv');print(s.round(3).to_string())
