from pathlib import Path
import copy,sys
import numpy as np,pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import jensenshannon
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,roc_auc_score
from run import Z,weights,fit,refs,draw,distance,corrected,BUD,METHODS
P=Path(__file__).resolve().parent

def logits(m,x):
 h=x
 for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):h=np.maximum(h@w+b,0)
 return h@m.coefs_[-1]+m.intercepts_[-1]
def grad(m,x,c):
 h=x;pre=[]
 for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):
  h=h@w+b;pre.append(h>0);h=np.maximum(h,0)
 v=m.coefs_[-1][:,c].T
 for w,k in zip(m.coefs_[-2::-1],pre[::-1]):v=(v*k)@w.T
 return v

def maps(m,x,c):
 v=grad(m,x,c);acc=np.zeros_like(x)
 for a in (np.arange(64)+.5)/64:acc+=grad(m,a*x,c)
 return {'Saliency':v,'IG':x*acc/64,'Gradient x Input':x*v}
def adm(p,q):
 c=p.argmax(1);dp=abs(p[np.arange(len(p)),c]-q[np.arange(len(q)),c]);js=jensenshannon(p,q,axis=1)**2;same=c==q.argmax(1)
 return c,dp,js,same,same&(dp<=.15)&(js<=.03)
def corruption(x,kind,rng):
 n=len(x);u=x.copy().reshape(-1,8,8)
 if kind=='Gaussian':u+=rng.normal(size=u.shape)*rng.choice([1,2,3],n)[:,None,None]
 elif kind=='Brightness':u+=rng.choice([1,2,3],n)[:,None,None]
 elif kind=='Contrast':
  a=u.mean((1,2),keepdims=True);u=a+(u-a)*rng.choice([.6,.8,1.2],n)[:,None,None]
 elif kind=='Blur':
  for i,s in enumerate(rng.choice([.5,.8,1.1],n)):u[i]=gaussian_filter(u[i],s)
 elif kind=='Occlusion':
  for i,(a,b) in enumerate(rng.integers(0,7,size=(n,2))):u[i,a:a+2,b:b+2]=8
 elif kind=='Salt-pepper':
  mask=rng.random(u.shape)<rng.choice([.03,.06,.12],n)[:,None,None];u[mask]=rng.choice([0,16],mask.sum())
 return np.clip(u.reshape(-1,64),0,16)
def profiles(m,xraw,c,sc):
 n=len(xraw);v=logits(m,sc.transform(xraw))[np.arange(n),c];regions=[np.array([(i+a)*8+j+b for a in range(2) for b in range(2)]) for i in range(0,8,2) for j in range(0,8,2)];refs={'black':np.zeros_like(xraw),'gray':np.full_like(xraw,8),'train_mean':np.broadcast_to(sc.mean_,xraw.shape),'image_mean':np.broadcast_to(xraw.mean(1,keepdims=True),xraw.shape)};out={}
 for name,r in refs.items():
  e=[]
  for idx in regions:
   z=xraw.copy();z[:,idx]=r[:,idx];e.append(abs(v-logits(m,sc.transform(z))[np.arange(n),c]))
  e=np.array(e).T;s=e.sum(1);out[name]=np.divide(e,s[:,None],out=np.full_like(e,np.nan),where=s[:,None]>1e-12)
 return out
def masked_output(m,x,c):
 mask=np.repeat(Z,8,axis=1);p=m.predict_proba((x[:,None,:]*mask).reshape(-1,64)).reshape(len(x),256,-1);return np.take_along_axis(p,c[:,None,None],axis=2)[...,0]
def main(seed):
 ds=load_digits();dr=[];mr=[];pr=[];rng=np.random.default_rng(seed+100000);tr,te=train_test_split(np.arange(len(ds.target)),test_size=.30,stratify=ds.target,random_state=seed);sc=StandardScaler().fit(ds.data[tr]);X=sc.transform(ds.data);Y=ds.target
 model=MLPClassifier(hidden_layer_sizes=(64,32),random_state=seed,batch_size=128,learning_rate_init=.001);ck={}
 for i in range(1,81):
  model.partial_fit(X[tr],Y[tr],classes=np.arange(10))
  if i in [20,40,80]:
   ck[i]=copy.deepcopy(model);p=model.predict_proba(X[te]);pr.append(dict(seed=seed,epoch=i,acc=accuracy_score(Y[te],p.argmax(1)),auc=roc_auc_score(Y[te],p,multi_class='ovr',average='macro')))
 ids=rng.choice(te,96,replace=False);xraw=ds.data[ids];x=X[ids];p=model.predict_proba(x);c=p.argmax(1);g=maps(model,x,c);prof=profiles(model,xraw,c,sc)
 for kind in ['Gaussian','Brightness','Contrast','Blur','Occlusion','Salt-pepper']:
  xpraw=corruption(xraw,kind,rng);xp=sc.transform(xpraw);q=model.predict_proba(xp);_,dp,js,same,ok=adm(p,q);h=maps(model,xp,c);prof2=profiles(model,xpraw,c,sc);refs4=list(prof);ev=np.stack([abs(prof[b]-prof2[b]).sum(1)/2 for b in refs4],1);eok=np.isfinite(ev).all(1);mapok=np.logical_and.reduce([(np.linalg.norm(g[k],axis=1)>1e-12)&(np.linalg.norm(h[k],axis=1)>1e-12) for k in g]);elig=ok&eok&mapok
  for k in g:
   d=distance(g[k],h[k]);raw=np.linalg.norm(g[k]-h[k],axis=1);inp=np.linalg.norm(x-xp,axis=1)
   for j in range(len(x)):
    row=dict(seed=seed,pair=j,observation_id=int(ids[j]),corruption=kind,method=k,dp=dp[j],js=js[j],same=same[j],admissible=ok[j],common=elig[j],eri=d[j],raw=raw[j],input=inp[j],pred=dp[j]);row.update({b:ev[j,l] for l,b in enumerate(refs4)});row.update(marginal=ev[j].mean(),reference_sd=ev[j].std(),reference_min=ev[j].min(),reference_max=ev[j].max());dr.append(row)
 pd.DataFrame(dr).to_csv(P/f'd_reference_{seed}.csv.gz',index=False,compression='gzip');pd.DataFrame(pr).to_csv(P/f'dm_predictors_{seed}.csv',index=False);print('D',seed,'done',flush=True)
 for ep0,ep1 in [(20,40),(40,80),(80,80)]:
  a0,a1=ck[ep0],ck[ep1];p0,p1=a0.predict_proba(x),a1.predict_proba(x);ct,dp,js,same,ok=adm(p0,p1);y0=masked_output(a0,x,ct);y1=masked_output(a1,x,ct);yy=np.concatenate([y0,y1]);k=len(x)
  for method in METHODS:
   exact=fit(method,np.broadcast_to(weights(method),(len(yy),1,256)),yy)[:,0];oracle=distance(exact[:k],exact[k:])
   for n in BUD:
    mu,var,se=refs(method,yy,n,rng);fin=distance(mu[:k],mu[k:]);snr=np.linalg.norm(mu,axis=1)**2/np.maximum(var,1e-30);aa,bb,po=draw(method,yy,n,8,rng);d,v,cl,M,Mp=corrected(aa[:k],bb[:k],aa[k:],bb[k:]);av=distance((aa[:k]+bb[:k])/2,(aa[k:]+bb[k:])/2);pooled=distance(po[:k],po[k:])
    for i in range(k):
     for j in range(8):mr.append(dict(seed=seed,pair=i,observation_id=int(ids[i]),from_epoch=ep0,to_epoch=ep1,method=method,n=n,repeat=j,admissible=ok[i],same=same[i],dp=dp[i],js=js[i],oracle=oracle[i],finite=fin[i],snr=min(snr[i],snr[k+i]),corrected=d[i,j],average=av[i,j],pooled=pooled[i,j],valid=v[i,j],clip=cl[i,j],M=M[i,j],Mp=Mp[i,j]))
 pd.DataFrame(mr).to_csv(P/f'm_checkpoint_{seed}.csv.gz',index=False,compression='gzip');print('M',seed,'done',flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
