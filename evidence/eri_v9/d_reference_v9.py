"""ERI-D independent real-data controlled feature shift and reference audit.

WDBC and Wine, binary logistic models, fixed seeds, held-out observations.
Exact linear-logit interventional attribution for each baseline.
Reference-specific functional evidence is the TV change of absolute
single-feature logit drops. This is an operational proxy, not causal truth.
Compare directional change, relative change, rank change and input distance.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.datasets import load_breast_cancer,load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from eri_reliability.core import admissibility,directional_distance
P=Path(__file__).resolve().parent

def main():
    rows=[]; predictors=[]
    for ds,data in [('WDBC',load_breast_cancer()),('Wine',load_wine())]:
        y=(data.target==0).astype(int)
        for seed in (201,202,203,204,205):
            tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
            x=StandardScaler().fit(data.data[tr]).transform(data.data)
            rng=np.random.default_rng(seed)
            model=LogisticRegression(max_iter=2000).fit(x[tr],y[tr]); w=model.coef_[0]
            ids=rng.choice(te,min(80,len(te)),replace=False); a=x[ids]; p=model.predict_proba(a)
            refs={'mean':x[tr].mean(0),'median':np.median(x[tr],axis=0),'low':np.quantile(x[tr],.25,axis=0),'high':np.quantile(x[tr],.75,axis=0)}
            # Rank feature dependence using training model only.
            order=np.argsort(abs(w)); low=order[:max(1,len(w)//3)]; high=order[-max(1,len(w)//3):]
            predictors.append(dict(dataset=ds,seed=seed,accuracy=model.score(x[te],y[te]),n=len(ids)))
            for kind in ('gaussian','offset','scale','low_weight','high_weight'):
                for severity in (.1,.25,.5):
                    b=a.copy()
                    if kind=='gaussian': b+=rng.normal(0,severity,b.shape)
                    elif kind=='offset': b+=severity
                    elif kind=='scale': b*=1+severity
                    else:
                        ix=low if kind=='low_weight' else high
                        b[:,ix]+=rng.normal(0,severity,(len(b),len(ix)))
                    q=model.predict_proba(b); adm=admissibility(p,q)
                    # Fix explanation baseline at training mean; vary functional probe reference.
                    u=(a-refs['mean'])*w; v=(b-refs['mean'])*w
                    d=directional_distance(u,v); raw=np.linalg.norm(u-v,axis=1)
                    un=np.linalg.norm(u,axis=1); vn=np.linalg.norm(v,axis=1)
                    rank_u=rankdata(u,axis=1); rank_v=rankdata(v,axis=1)
                    rc=rank_u-rank_u.mean(1,keepdims=True); rd=rank_v-rank_v.mean(1,keepdims=True)
                    den=np.linalg.norm(rc,axis=1)*np.linalg.norm(rd,axis=1)
                    rank=1-np.divide((rc*rd).sum(1),den,out=np.full(len(a),np.nan),where=den>0)
                    evidence={}
                    for key,r in refs.items():
                        g,h=abs((a-r)*w),abs((b-r)*w)
                        gn,hn=g.sum(1),h.sum(1)
                        g=np.divide(g,gn[:,None],out=np.full_like(g,np.nan),where=gn[:,None]>1e-12)
                        h=np.divide(h,hn[:,None],out=np.full_like(h,np.nan),where=hn[:,None]>1e-12)
                        evidence[key]=abs(g-h).sum(1)/2
                    for i,idx in enumerate(ids):
                        ev={key:float(vv[i]) for key,vv in evidence.items()}
                        eligible=bool(adm.accepted[i] and un[i]>1e-12 and vn[i]>1e-12 and np.isfinite(rank[i]) and all(np.isfinite(list(ev.values()))))
                        rows.append(dict(dataset=ds,seed=seed,pair=int(idx),shift=kind,severity=severity,accepted=bool(adm.accepted[i]),common=eligible,directional=float(d[i]),relative=float(raw[i]/max(un[i],1e-12)),rank=float(rank[i]),input=float(np.linalg.norm(a[i]-b[i])),probability=float(adm.delta_probability[i]),**ev))
    df=pd.DataFrame(rows);df.to_csv(P/'d_reference_v9_pairs.csv',index=False)
    pd.DataFrame(predictors).to_csv(P/'d_reference_v9_predictors.csv',index=False)
    out=[]
    for key,g in df.groupby(['dataset','seed','shift']):
        h=g[g.common]
        for ref in ('mean','median','low','high'):
            for metric in ('directional','relative','rank','input','probability'):
                rho=spearmanr(h[metric],h[ref]).statistic if len(h)>2 else np.nan
                out.append(dict(dataset=key[0],seed=key[1],shift=key[2],reference=ref,metric=metric,candidates=len(g),common=len(h),rho=rho))
    summary=pd.DataFrame(out);summary.to_csv(P/'d_reference_v9_summary.csv',index=False)
    print('records',len(df),'common',int(df.common.sum()))
    wide=summary.pivot(index=['dataset','seed','shift','reference'],columns='metric',values='rho').reset_index()
    for baseline in ('relative','rank','input','probability'):
        wide[baseline+'_contrast']=wide.directional-wide[baseline]
    for (ds,shift),g in wide.groupby(['dataset','shift']):
        for baseline in ('relative','rank','input','probability'):
            c=g[baseline+'_contrast']; per=g.groupby('seed')[baseline+'_contrast'].min()
            print(ds,shift,baseline,'mean_contrast',c.mean(),'worst_reference_seed_mean',per.mean(),'positive_all_references_seeds',int((per>0).sum()),'valid_seeds',int(per.notna().sum()))
if __name__=='__main__':main()
