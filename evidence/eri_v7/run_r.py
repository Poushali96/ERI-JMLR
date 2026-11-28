from pathlib import Path
from itertools import combinations
import numpy as np,pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from run_dm import adm
from run import distance
P=Path(__file__).resolve().parent

def gradient(m,x):
 h=x;pre=[]
 for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):h=h@w+b;pre.append(h>0);h=np.maximum(h,0)
 v=np.broadcast_to(m.coefs_[-1][:,0],h.shape)
 for w,k in zip(m.coefs_[-2::-1],pre[::-1]):v=(v*k)@w.T
 return v

def map_(m,x,sign,method):
 if method=='IG':
  acc=np.zeros_like(x)
  for a in (np.arange(64)+.5)/64:acc+=gradient(m,a*x)
  return x*acc/64*sign[:,None]
 return x*gradient(m,x)*sign[:,None]

def merge(g,i,j):
 g=g.copy();g[:,i]+=g[:,j];return np.delete(g,j,axis=1)

def run():
 ds=load_breast_cancer();z=ds.data;y=ds.target;F=list(ds.feature_names);rows=[];alts=[];maps=[];n=z.shape[1];comb=list(combinations(range(n),2))
 for seed in [71,72,73]:
  tr,te=train_test_split(np.arange(len(y)),test_size=.30,stratify=y,random_state=seed);sc=StandardScaler().fit(z[tr]);x=sc.transform(z[tr]);w=sc.transform(z[te]);C=np.corrcoef(x.T);ordered=sorted(comb,key=lambda ij:-abs(C[ij]));p1=ordered[0];p2=next(p for p in ordered if not set(p)&set(p1));p3=ordered[-1]
  for kind,(a,b) in [('top1',p1),('top2',p2),('low_corr',p3)]:
   k0=np.delete(np.arange(n),a);k1=np.delete(np.arange(n),b);ks=[k0,k1];mods=[];probs=[]
   for i,k in enumerate(ks):
    m=MLPClassifier(hidden_layer_sizes=(64,32),max_iter=500,early_stopping=True,random_state=seed+1000*i).fit(x[:,k],y[tr]);mods.append(m);probs.append(m.predict_proba(w[:,k]))
   p,q=probs;c,dp,js,same,ok=adm(p,q);aucs=[roc_auc_score(y[te],v[:,1]) for v in probs];mae=abs(p[:,1]-q[:,1]).mean();func={}
   for name,ref in [('mean',np.zeros(n)),('median',np.median(x,axis=0))]:
    dd=[];rr=[]
    for idx in [[a,b]]+[[j] for j in range(n) if j not in [a,b]]:
     u=w.copy();u[:,idx]=ref[idx];pp=[m.predict_proba(u[:,k])[:,1] for m,k in zip(mods,ks)];dd.extend(abs(pp[0]-pp[1]));rr.extend(abs((p[:,1]-pp[0])-(q[:,1]-pp[1])))
    func[f'intervention_mae_{name}']=np.mean(dd);func[f'response_mae_{name}']=np.mean(rr)
   guard=min(aucs)>=.65 and abs(aucs[0]-aucs[1])<=.03 and mae<=.05 and ok.mean()>=.8 and max(func['response_mae_mean'],func['response_mae_median'])<=.05
   for method in ['IG','Gradient x Input']:
    g=np.zeros_like(w);h=np.zeros_like(w);g[:,k0]=map_(mods[0],w[:,k0],2*c-1,method);h[:,k1]=map_(mods[1],w[:,k1],2*c-1,method);v=ok&(np.linalg.norm(g,axis=1)>1e-12)&(np.linalg.norm(h,axis=1)>1e-12);G,H=g[v],h[v];d0=distance(G,H).mean();scores=[]
    for i,j in comb:
     dg=distance(merge(G,i,j),merge(H,i,j)).mean();scores.append(dg);alts.append(dict(seed=seed,kind=kind,declared=F[a]+' + '+F[b],method=method,merge_i=F[i],merge_j=F[j],is_declared=(i,j)==(a,b),correlation=C[i,j],distance=dg))
    dg=scores[comb.index((a,b))];other=np.delete(scores,comb.index((a,b)));rows.append(dict(seed=seed,kind=kind,declared=F[a]+' + '+F[b],correlation=C[a,b],method=method,auc1=aucs[0],auc2=aucs[1],prediction_mae=mae,coverage=ok.mean(),map_coverage=v.mean(),guardrail=guard,ordinary=d0,correct=dg,wrong_median=np.median(other),wrong_min=other.min(),wrong_max=other.max(),rank=1+int(np.sum(other<dg)),**func))
    for i,gi,hi in zip(te[v],G,H):maps.append(dict(seed=seed,kind=kind,method=method,observation_id=i,**{f'g{k}':gi[k] for k in range(n)},**{f'h{k}':hi[k] for k in range(n)}))
 pd.DataFrame(rows).to_csv(P/'r_alignment_results.csv',index=False);pd.DataFrame(alts).to_csv(P/'r_alignment_alternatives.csv.gz',index=False,compression='gzip');pd.DataFrame(maps).to_csv(P/'r_alignment_maps.csv.gz',index=False,compression='gzip');print(pd.DataFrame(rows)[['seed','kind','method','correlation','guardrail','ordinary','correct','wrong_median','rank','prediction_mae']].round(4).to_string(index=False))
if __name__=='__main__':run()
