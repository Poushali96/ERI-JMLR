"""Digits MLP study: exact Gaussian-smoothed gradient reference for one-hidden-layer
ReLU classifiers (32 units, LBFGS, at most 300 iterations, training seeds 0-2).
Same evaluation design as run_cnn.py. Reimplemented from the paper's description;
with these seeds it reproduces the reported table exactly.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import sys,json,itertools
import numpy as np,pandas as pd
from scipy.special import ndtr
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from pathlib import Path
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
X,y=load_digits(return_X_y=True);Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=20261127,stratify=y);sc=StandardScaler().fit(Xtr);Xtr=sc.transform(Xtr);Xte=sc.transform(Xte)
seeds=[0,1,2]; ns=[4,16,64]; names=['Saliency','IG','SG-sd0.1','SG-sd0.3']; allrows=[]; conditions=[]
for seed in seeds:
 clf=MLPClassifier(hidden_layer_sizes=(32,),activation='relu',solver='lbfgs',max_iter=300,random_state=seed).fit(Xtr,ytr)
 W,V=clf.coefs_; b,c=clf.intercepts_
 wn=np.linalg.norm(W,axis=0); assert np.all(wn>0)
 np.savez(out/f'model_seed{seed}.npz',W=W,V=V,b=b,c=c)
 test_accuracy=float(accuracy_score(yte,clf.predict(Xte)))
 logits=lambda x: np.maximum(x@W+b,0)@V+c
 rng=np.random.default_rng(71000+seed); x=Xte[:128]; t=logits(x).argmax(1); cand=x[:,None,:]+.1*rng.standard_normal((128,16,64)); keep=logits(cand).argmax(-1)==t[:,None]
 ids=[]; yy=[]
 for i in range(len(x)):
  j=np.where(keep[i])[0][:4];
  if len(j)==4: ids.append(i);yy.append(cand[i,j]);
 x=x[ids]; t=t[ids]; ypair=np.asarray(yy); N=len(x); assert N>0
 # flattened inputs with originals followed by 4 neighbors per input; class held fixed
 Z=np.concatenate([x[:,None,:],ypair],axis=1).reshape(-1,64); T=np.repeat(t,5); H=Z@W+b; weights=V[:,T].T
 def grad(a):return (a*weights)@W.T
 sal=grad(H>0)
 # IG from zero baseline (training standardized mean), exact path-integrated active fractions
 h0=b[None,:]; diff=H-h0
 frac=np.where((h0>=0)&(H>=0),1.,np.where((h0<=0)&(H<=0),0.,np.where(h0>0,h0/np.where(diff!=0,-diff,1),H/np.where(diff!=0,diff,1))))
 ig=Z*grad(frac)
 for block in range(1,11):
  refs=[sal,ig]; maps=[]
  for k,sd in enumerate([.1,.3]):
   refs.append(grad(ndtr(H/(sd*wn))))
   # original/neighbor and replicate random streams all independent by construction;
   # budgets nested within each replicate bank. Chunk to reduce memory.
   rg=np.random.default_rng(181000+block*1000+seed*10+k); sg=np.empty((2,len(ns),len(Z),64))
   for j in range(0,len(Z),64):
    sl=slice(j,min(j+64,len(Z))); z=Z[sl]; h=H[sl]; wt=weights[sl]; L=len(z)
    for r in range(2):
     noise=rg.standard_normal((L,64,64))*sd
     mask=(h[:,None,:]+noise@W)>0
     for q,n in enumerate(ns):sg[r,q,sl]=(mask[:,:n].mean(1)*wt)@W.T
   maps.append(sg)
  # per-input means over four neighbors for the numerator; original norm for denominator.
  def components(a,b):
   a=a.reshape(N,5,64);b=b.reshape(N,5,64); da=a[:,1:]-a[:,:1]; db=b[:,1:]-b[:,:1]
   return (da*db).sum(-1).mean(1),(a[:,0]*b[:,0]).sum(-1)
  refcom=[components(r,r) for r in refs]
  def score(c):
   u,v=np.mean(c[0]),np.mean(c[1]);return np.sqrt(max(u,0)/v) if v>0 else np.nan
  ref_scores=np.array([score(c) for c in refcom]);conditions.append(dict(block=block,seed=seed,test_accuracy=test_accuracy,n_inputs=N,ref_scores=dict(zip(names,ref_scores.tolist()))))
  for q,n in enumerate(ns):
   for i,name in enumerate(names):
    if i<2:a=b=refs[i]
    else:a,b=maps[i-2][:,q]
    mean=(a+b)/2
    for label,com in [('one_call',components(a,a)),('equal_compute_average',components(mean,mean)),('cross_replicate_corrected',components(a,b))]:
     s=score(com); allrows.append(dict(block=block,seed=seed,budget=n,explainer=name,estimator=label,estimate=s,exact=ref_scores[i],abs_error=abs(s-ref_scores[i]),num=np.mean(com[0]),den=np.mean(com[1]),n_inputs=N))
 print('model',seed,'done, accuracy',conditions[-1]['test_accuracy'],'inputs',N,flush=True)
f=pd.DataFrame(allrows); f.to_csv(out/'scores.csv',index=False); rows=[]
for (block,seed,n,e),g in f.groupby(['block','seed','budget','estimator']):
 g=g.set_index('explainer').loc[names]; a=g.estimate.to_numpy();b=g.exact.to_numpy();pairs=list(itertools.combinations(range(4),2));rows.append(dict(block=int(block),seed=int(seed),budget=int(n),estimator=e,wrong_pairs=sum((a[i]-a[j])*(b[i]-b[j])<0 for i,j in pairs),ties=sum((a[i]-a[j])==0 for i,j in pairs),correct_winner=bool(np.argmin(a)==np.argmin(b)),mean_stochastic_abs_error=float(g.loc[names[2:]].abs_error.mean()),negative_num=int((g.num<0).sum()),undefined=int(g.estimate.isna().sum())))
r=pd.DataFrame(rows);r.to_csv(out/'rankings.csv',index=False); summary=r.groupby('estimator').agg(wrong_pairs=('wrong_pairs','sum'),correct_winners=('correct_winner','sum'),mean_stochastic_abs_error=('mean_stochastic_abs_error','mean'),negative_num=('negative_num','sum'),undefined=('undefined','sum')).reset_index();print(summary.to_string(index=False));print(r.groupby(['budget','estimator']).agg(wrong_pairs=('wrong_pairs','sum'),correct_winners=('correct_winner','sum'),mean_abs_error=('mean_stochastic_abs_error','mean')).to_string()); (out/'summary.json').write_text(json.dumps({'conditions':conditions,'summary':summary.to_dict(orient='records'),'scope':'3 fixed training seeds, 10 new independent attribution blocks, 3 nested budgets, 6 pair comparisons each; descriptive no population generalization; 2n equal compute; exact population reference for signed class-logit gradients of one-hidden-layer MLP and exact deterministic IG; data split and protocol fixed in script before execution.'},indent=2))
