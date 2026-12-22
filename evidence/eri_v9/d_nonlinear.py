"""Nonlinear ERI-D follow-up: fixed mean-baseline IG vs model-only paired interventions.
No tuning on test outcomes. Reference probes use finite joint group replacements,
not IG or derivatives. Operational evidence, not causal ground truth."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits
from eri_reliability.core import admissibility,directional_distance
P=Path(__file__).resolve().parent
def logits(m,x):
    h=x
    for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):h=np.maximum(h@w+b,0)
    return h@m.coefs_[-1]+m.intercepts_[-1]
def grad(m,x,c):
    h=x; masks=[]
    for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):
        h=h@w+b;masks.append(h>0);h=np.maximum(h,0)
    v=m.coefs_[-1][:,c].T
    for w,k in zip(m.coefs_[-2::-1],masks[::-1]):v=(v*k)@w.T
    return v
def ig(m,x,c):
    return x*sum(grad(m,x*t,c) for t in (np.arange(64)+.5)/64)/64
def profiles(m,x,c,refs):
    n=len(x);base=logits(m,x)[np.arange(n),c];out={}
    groups=[[(i+a)*8+j+b for a in range(2) for b in range(2)] for i in range(0,8,2) for j in range(0,8,2)]
    for name,r in refs.items():
        r=np.broadcast_to(r,x.shape); drops=[]
        for group in groups:
            z=x.copy();z[:,group]=r[:,group]
            drops.append(abs(base-logits(m,z)[np.arange(n),c]))
        e=np.array(drops).T;s=e.sum(1,keepdims=True)
        out[name]=np.divide(e,s,out=np.full_like(e,np.nan),where=s>1e-12)
    return out
def main():
    rows=[]
    for seed in (301,302,303,304,305):
        data=load_digits();rng=np.random.default_rng(seed)
        tr,te=train_test_split(np.arange(len(data.target)),test_size=.3,stratify=data.target,random_state=seed)
        sc=StandardScaler().fit(data.data[tr]);x=sc.transform(data.data)
        m=MLPClassifier(hidden_layer_sizes=(64,32),max_iter=300,early_stopping=True,random_state=seed).fit(x[tr],data.target[tr])
        ids=rng.choice(te,96,replace=False);a=x[ids];raw=data.data[ids];p=m.predict_proba(a);c=p.argmax(1);u=ig(m,a,c)
        refs={'zero':sc.transform(np.zeros((1,64))),'mean':np.zeros((1,64)),'median':np.median(x[tr],axis=0),'donor':x[rng.choice(tr,len(ids),replace=True)]}
        base=profiles(m,a,c,refs)
        for kind in ('gaussian','brightness','contrast','blur','occlusion','salt_pepper'):
            for severity in (1,2,3):
                z=raw.copy().reshape(-1,8,8)
                if kind=='gaussian':z+=rng.normal(0,severity,z.shape)
                elif kind=='brightness':z+=severity
                elif kind=='contrast':
                    center=z.mean((1,2),keepdims=True);z=center+(z-center)*(1-.15*severity)
                elif kind=='blur':
                    z=gaussian_filter(z,sigma=(0,.35*severity,.35*severity))
                elif kind=='occlusion':
                    for i,(j,k) in enumerate(rng.integers(0,7,(len(z),2))):z[i,j:j+2,k:k+2]=8
                else:
                    mask=rng.random(z.shape)<.04*severity;z[mask]=rng.choice([0,16],mask.sum())
                b=sc.transform(np.clip(z.reshape(-1,64),0,16));q=m.predict_proba(b);ad=admissibility(p,q);v=ig(m,b,c);new=profiles(m,b,c,refs)
                dist=directional_distance(u,v);norm=np.linalg.norm(u,axis=1);relative=np.linalg.norm(u-v,axis=1)/np.maximum(norm,1e-12)
                ev={k:abs(base[k]-new[k]).sum(1)/2 for k in refs}
                for i,idx in enumerate(ids):
                    values={k:float(t[i]) for k,t in ev.items()}
                    ok=bool(ad.accepted[i] and norm[i]>1e-12 and np.linalg.norm(v[i])>1e-12 and np.isfinite(list(values.values())).all())
                    rows.append(dict(seed=seed,pair=int(idx),shift=kind,severity=severity,accepted=bool(ad.accepted[i]),common=ok,directional=float(dist[i]),relative=float(relative[i]),input=float(np.linalg.norm(a[i]-b[i])),probability=float(ad.delta_probability[i]),**values))
    df=pd.DataFrame(rows);df.to_csv(P/'d_nonlinear_pairs.csv',index=False)
    out=[]
    for (seed,shift),g in df.groupby(['seed','shift']):
        h=g[g.common]
        for ref in ('zero','mean','median','donor'):
            for metric in ('directional','relative','input','probability'):
                out.append(dict(seed=seed,shift=shift,reference=ref,metric=metric,n=len(h),rho=spearmanr(h[metric],h[ref]).statistic if len(h)>2 else np.nan))
    s=pd.DataFrame(out);s.to_csv(P/'d_nonlinear_summary.csv',index=False)
    w=s.pivot(index=['seed','shift','reference'],columns='metric',values='rho').reset_index()
    print('records',len(df),'common',int(df.common.sum()))
    for shift,g in w.groupby('shift'):
        for metric in ('relative','input','probability'):
            contrast=g.directional-g[metric];worst=contrast.groupby(g.seed).min()
            print(shift,metric,'mean_contrast',contrast.mean(),'worst_reference_seed_mean',worst.mean(),'positive_all_refs',int((worst>0).sum()),'valid_seeds',int(worst.notna().sum()))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
