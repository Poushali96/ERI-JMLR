import numpy as np, pandas as pd, time, itertools
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score,accuracy_score
from scipy.spatial.distance import jensenshannon
from scipy.special import comb
from pathlib import Path
P=Path(__file__).resolve().parent
BUD=[50,100,250,500]; METHODS=['LIME-style','KernelSHAP-style','RISE-style']; D=8
Z=np.array(list(itertools.product([0.,1.],repeat=D)))
S=Z.sum(1); ZL=np.column_stack([np.ones(len(Z)),Z]); ZK=Z[:,:-1]-Z[:,[-1]]
KL=np.exp(-(D-S)/(2*(.75*np.sqrt(D))**2)); KS=np.zeros(len(Z)); ii=(S>0)&(S<D); KS[ii]=(D-1)/(comb(D,S[ii])*S[ii]*(D-S[ii])); KS/=KS.sum(); UNI=np.ones(len(Z))/len(Z)
def weights(m): return KS if m=='KernelSHAP-style' else UNI

def fit(m, counts, y):
    w=counts.astype(float); w/=w.sum(-1,keepdims=True)
    if m=='RISE-style': return (w*y[:,None,:])@Z*2
    if m=='LIME-style':
        design=ZL; w*=KL; w/=w.sum(-1,keepdims=True); yy=y; reg=np.diag([0]+[1e-5]*D)
    else:
        design=ZK; yy=y-y[:,[0]]-(y[:,[-1]]-y[:,[0]])*Z[:,[-1]].T; reg=np.eye(D-1)*1e-9
    outer=(design[:,:,None]*design[:,None,:]).reshape(256,-1)
    gram=(w@outer).reshape(*w.shape[:-1],design.shape[1],design.shape[1])+reg
    rhs=(w*yy[:,None,:])@design
    beta=np.linalg.solve(gram,rhs[...,None])[...,0]
    if m=='LIME-style': return beta[...,1:]
    return np.concatenate([beta,(y[:,[-1]]-y[:,[0]])[:,None,:]-beta.sum(-1,keepdims=True)],-1)

def distance(a,b):
    n=np.linalg.norm(a,axis=-1); k=np.linalg.norm(b,axis=-1)
    u=np.divide(a,n[...,None],out=np.zeros_like(a),where=n[...,None]>1e-12); v=np.divide(b,k[...,None],out=np.zeros_like(b),where=k[...,None]>1e-12)
    return np.linalg.norm(u-v,axis=-1)
def corrected(a,b,c,d):
    m=(a*b).sum(-1); mp=(c*d).sum(-1); valid=(m>0)&(mp>0); cross=((a+b)*(c+d)).sum(-1)/4
    cos=np.divide(cross,np.sqrt(np.maximum(m*mp,0)),out=np.full_like(m,np.nan),where=valid); clip=valid&(np.abs(cos)>1)
    return np.sqrt(2-2*np.clip(cos,-1,1)),valid,clip,m,mp

def refs(m,y,n,rng):
    counts=rng.multinomial(n,weights(m),size=(len(y),128)); v=fit(m,counts,y); mu=v.mean(1); var=((v-mu[:,None])**2).sum(-1).mean(1)*128/127; return mu,var,np.sqrt(var/128)

def draw(m,y,n,k,rng):
    ct=rng.multinomial(n,weights(m),size=(len(y),2*k)); v=fit(m,ct,y); pooled=fit(m,ct[:,::2]+ct[:,1::2],y); return v[:,::2],v[:,1::2],pooled

def main():
 rows=[]; predictors=[]; timings=[]; adapt=[]
 for dataset,data in [('Digits',load_digits()),('WDBC',load_breast_cancer())]:
  for seed in range(3):
   rng=np.random.default_rng(10000+seed+(dataset=='WDBC')*100)
   train,test=train_test_split(np.arange(len(data.target)),test_size=.30,stratify=data.target,random_state=seed)
   sc=StandardScaler().fit(data.data[train]); X=sc.transform(data.data); y=data.target
   model=MLPClassifier(hidden_layer_sizes=(64,32),max_iter=500,random_state=seed,early_stopping=True).fit(X[train],y[train]); p=model.predict_proba(X[test]); predictors.append(dict(dataset=dataset,seed=seed,accuracy=accuracy_score(y[test],p.argmax(1)),auc=roc_auc_score(y[test],p[:,1]) if p.shape[1]==2 else roc_auc_score(y[test],p,multi_class='ovr',average='macro')))
   pick=rng.choice(test,48,replace=False); x=X[pick]; sig=rng.choice([.15,.35,.70],48); xp=x+rng.normal(size=x.shape)*sig[:,None]; xx=np.concatenate([x,xp]); pp=model.predict_proba(xx); cc=pp[:48].argmax(1); target=np.tile(cc,2); dp=np.abs(pp[:48][np.arange(48),cc]-pp[48:][np.arange(48),cc]); js=jensenshannon(pp[:48],pp[48:],axis=1)**2; same=cc==pp[48:].argmax(1)
   groups=np.array_split(np.arange(X.shape[1]),D); masks=np.zeros((256,X.shape[1]));
   for j,g in enumerate(groups): masks[:,g]=Z[:,j,None]
   preds=model.predict_proba((xx[:,None,:]*masks).reshape(-1,X.shape[1])).reshape(len(xx),256,-1); yy=np.take_along_axis(preds,target[:,None,None],axis=2)[...,0]
   for m in METHODS:
    exact=fit(m,np.broadcast_to(weights(m),(len(yy),1,256)),yy)[:,0]; oracle=distance(exact[:48],exact[48:]);
    for n in BUD:
     mu,var,refse=refs(m,yy,n,rng); fin=distance(mu[:48],mu[48:]); snr=np.linalg.norm(mu,axis=1)**2/np.maximum(var,1e-30)
     a,b,pool=draw(m,yy,n,8,rng); da,valid,clip,M,Mp=corrected(a[:48],b[:48],a[48:],b[48:]); av=distance((a[:48]+b[:48])/2,(a[48:]+b[48:])/2); po=distance(pool[:48],pool[48:]); single=distance(a[:48],a[48:]);
     N=((a[:48]-a[48:])*(b[:48]-b[48:])).sum(-1)
     for i in range(48):
      for j in range(8): rows.append(dict(dataset=dataset,seed=seed,pair=i,repeat=j,method=m,n=n,dp=dp[i],js=js[i],same=same[i],sigma=sig[i],oracle=oracle[i],finite=fin[i],refse=max(refse[i],refse[i+48]),finite_map_bias=max(np.linalg.norm(mu[i]-exact[i]),np.linalg.norm(mu[i+48]-exact[i+48])),snr=min(snr[i],snr[i+48]),corrected=da[i,j],average=av[i,j],pooled=po[i,j],single=single[i,j],valid=valid[i,j],clip=clip[i,j],N=N[i,j],M=M[i,j],Mp=Mp[i,j],raw_truth=np.sum((mu[i]-mu[i+48])**2)))
     tm=time.perf_counter(); ct=rng.choice(256,size=(8,2*n),p=weights(m)); temp=xx[:8,None,:]*masks[ct]; pr=model.predict_proba(temp.reshape(-1,X.shape[1])).reshape(8,2*n,-1); ep=model.predict_proba(np.concatenate([xx[:8],np.zeros_like(xx[:8])])) if m=='KernelSHAP-style' else None; elapsed=time.perf_counter()-tm
     counts=np.stack([np.stack([np.bincount(c[:n],minlength=256),np.bincount(c[n:],minlength=256)]) for c in ct]); tm=time.perf_counter(); fit(m,counts,yy[:8]); solve=time.perf_counter()-tm; timings.append(dict(dataset=dataset,seed=seed,method=m,n=n,endpoint_queries=2*n+(2 if m=='KernelSHAP-style' else 0),predict_seconds_per_endpoint=elapsed/8,fit_seconds_per_endpoint=solve/8))
    a,b,_=draw(m,yy,50,8,rng); noise=((a-b)**2).sum(-1)/2; sp=(a*b).sum(-1)/np.maximum(noise,1e-30); sp=np.minimum(sp[:48],sp[48:]); choose=np.select([sp>=20,sp>=8,sp>=2],[50,100,250],default=450)
    for n in [50,100,250,450]:
     ids,jj=np.where(choose==n)
     if not len(ids): continue
     yy2=np.concatenate([yy[ids],yy[ids+48]]); a,b,pool=draw(m,yy2,n,1,rng); k=len(ids); d,v,cl,_,_=corrected(a[:k],b[:k],a[k:],b[k:]); av=distance((a[:k]+b[:k])/2,(a[k:]+b[k:])/2)
     for z,(i,j) in enumerate(zip(ids,jj)): adapt.append(dict(dataset=dataset,seed=seed,pair=i,repeat=j,method=m,n=n,total_per_rep=n+50,dp=dp[i],js=js[i],same=same[i],oracle=oracle[i],corrected=d[z,0],average=av[z,0],valid=v[z,0],clip=cl[z,0]))
   print(dataset,seed,'done',flush=True)
   pd.DataFrame(rows).to_csv(P/'pairs.csv.gz',index=False,compression='gzip'); pd.DataFrame(predictors).to_csv(P/'predictors.csv',index=False);pd.DataFrame(timings).to_csv(P/'timings.csv',index=False);pd.DataFrame(adapt).to_csv(P/'adaptive.csv.gz',index=False,compression='gzip')
if __name__=='__main__': main()
