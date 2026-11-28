"""Functional ERI-R audit with exact on-manifold duplicate equivalence.

Real held-out WDBC/Wine inputs, independent training seeds. Fit a nonlinear
classifier before adding redundant copies. Construct two mathematically
equivalent wrappers on the exact-duplicate manifold, and a cross-group
negative control. Probe the wrappers with both joint and individual
interventions. This validates controlled alignment, not trained-model
equivalence under naturally correlated features.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer,load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from eri_reliability.core import admissibility,directional_distance,group_sum
P=Path(__file__).resolve().parent

def logit(m,x):
    h=x
    for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):h=np.maximum(h@w+b,0)
    return (h@m.coefs_[-1]+m.intercepts_[-1]).ravel()
def grad(m,x):
    h=x;masks=[]
    for w,b in zip(m.coefs_[:-1],m.intercepts_[:-1]):
        h=h@w+b;masks.append(h>0);h=np.maximum(h,0)
    v=np.broadcast_to(m.coefs_[-1].T,(len(x),m.coefs_[-1].shape[0])).copy()
    for w,k in zip(m.coefs_[-2::-1],masks[::-1]):v=(v*k)@w.T
    return v
def main():
    rows=[]
    for ds,data in [('WDBC',load_breast_cancer()),('Wine',load_wine())]:
        y=(data.target==0).astype(int)
        for seed in (401,402,403,404,405):
            rng=np.random.default_rng(seed)
            tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
            x=StandardScaler().fit(data.data[tr]).transform(data.data)
            m=MLPClassifier(hidden_layer_sizes=(32,16),max_iter=350,early_stopping=True,random_state=seed).fit(x[tr],y[tr])
            # Pick important coordinate on training only.
            j=int(np.argmax(np.mean(abs(grad(m,x[tr])),axis=0)))
            k=int(np.argsort(np.mean(abs(grad(m,x[tr])),axis=0))[-2])
            ids=rng.choice(te,min(80,len(te)),replace=False)
            z=x[ids];d=z.shape[1];a=np.column_stack([z,z[:,j]])
            groups=[[i] if i!=j else [i,d] for i in range(d)]
            wrong=[[i] if i!=k else [i,d] for i in range(d)]
            def reduce(v,copy=False):
                u=v[:,:d].copy()
                if copy:u[:,j]=v[:,d]
                return u
            def wrapper(v,copy=False):
                return logit(m,reduce(v,copy))
            def prob(v,copy=False):
                return m.predict_proba(reduce(v,copy))
            def maps(v,copy=False):
                u=reduce(v,copy);g=grad(m,u);ig=u*sum(grad(m,u*t) for t in (np.arange(64)+.5)/64)/64
                out={}
                for key,h in [('saliency',g),('ig',ig),('grad_input',u*g)]:
                    h=np.column_stack([h,np.zeros(len(v))])
                    if copy:h[:,d]=h[:,j];h[:,j]=0
                    out[key]=h
                return out
            def response(v,copy,indices,fill):
                u=v.copy();u[:,indices]=fill
                return wrapper(u,copy)-wrapper(v,copy)
            base=maps(a)
            for alpha in (0.,.5,.9,1.):
                b=a.copy()
                # Perturb the redundant copy toward the original coordinate.
                b[:,d]=alpha*a[:,j]+(1-alpha)*z[:,k]
                pb=prob(b,True);p=prob(a);ok=admissibility(p,pb).accepted
                other=maps(b,True)
                for method,g in base.items():
                    h=other[method];un=directional_distance(g,h)
                    al=directional_distance(group_sum(g,groups),group_sum(h,groups))
                    wa=directional_distance(group_sum(g,wrong),group_sum(h,wrong))
                    # Separate negative control: exchange credit with a non-group feature.
                    cross=g.copy();cross[:,j],cross[:,k]=g[:,k],g[:,j]
                    neg=directional_distance(group_sum(g,groups),group_sum(cross,groups))
                    # This attribution-only negative control is not a model transition.
                    for i,idx in enumerate(ids):
                        rows.append(dict(dataset=ds,seed=seed,pair=int(idx),alpha=alpha,method=method,accepted=bool(ok[i]),unprojected=float(un[i]),correct=float(al[i]),wrong=float(wa[i]),cross_credit_control=float(neg[i]),logit_diff=float(abs(wrapper(a)[i]-wrapper(b,True)[i])),joint_response_diff=float(abs(response(a,False,[j,d],0.)[i]-response(b,True,[j,d],0.)[i])),individual_response_diff=float(abs(response(a,False,[j],0.)[i]-response(b,True,[j],0.)[i]))))
    df=pd.DataFrame(rows);df.to_csv(P/'r_functional_pairs.csv',index=False)
    out=[]
    for key,g in df.groupby(['dataset','seed','alpha','method']):
        h=g[g.accepted]
        out.append(dict(dataset=key[0],seed=key[1],alpha=key[2],method=key[3],coverage=len(h)/len(g),**{c:h[c].mean() for c in ('unprojected','correct','wrong','cross_credit_control','logit_diff','joint_response_diff','individual_response_diff')}))
    s=pd.DataFrame(out);s.to_csv(P/'r_functional_summary.csv',index=False)
    print('records',len(df),'accepted',int(df.accepted.sum()))
    print(s.groupby(['dataset','alpha','method']).mean(numeric_only=True).drop(columns='seed').to_string())
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
