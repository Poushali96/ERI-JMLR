import pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
p=pd.read_csv(P.parent/'eri_v4/predictions.csv.gz')
keys=['day','branch','session','segment','window','dataset','task','label']
a=p[p.method=='directional_markov_adaptive'][keys+['score','lo','hi']].merge(p[p.method=='directional_expanding'][keys+['score']],on=keys,validate='one_to_one',suffixes=('','_logistic'))
assert ((a.lo<=a.score+1e-9)&(a.score<=a.hi+1e-9)).all()
rows=[]
for (dataset,task,day),g in a.groupby(['dataset','task','day']):
 y=g.label.to_numpy();lo=g.lo.to_numpy();hi=g.hi.to_numpy();s=g.score.to_numpy();l=g.score_logistic.to_numpy()
 def record(method,d):
  ok=d>=0; rows.append(dict(dataset=dataset,task=task,day=day,method=method,n=len(y),accepted=ok.sum(),coverage=ok.mean(),error=(d[ok]!=y[ok]).mean() if ok.any() else np.nan,recall=((d==1)&(y==1)).sum()/y.sum() if y.sum() else np.nan,cost=((d[ok]!=y[ok]).sum()+.2*(~ok).sum())/len(y),width=np.mean(hi-lo)))
 for name,d in [('sign',np.where(hi<.5,0,np.where(lo>.5,1,-1))),('minimax',np.where(hi<=.2,0,np.where(lo>=.8,1,-1)))]:
  record(name,d);k=(d>=0).sum()
  for label,score in [('markov',s),('logistic',l)]:
   idx=np.argsort(-np.abs(score-.5),kind='stable')[:k];pred=np.full(len(y),-1);pred[idx]=(score[idx]>=.5).astype(int);record(name+'_'+label+'_matched',pred)
 for label,score in [('markov',s),('logistic',l)]:record(label+'_all',(score>=.5).astype(int))
r=pd.DataFrame(rows);r.to_csv(P/'day_results.csv',index=False);r.groupby(['dataset','task','method'])[['coverage','error','recall','cost','width']].mean().to_csv(P/'summary.csv');print(r.groupby(['dataset','task','method'])[['coverage','error','recall','cost']].mean().round(3).to_string())
