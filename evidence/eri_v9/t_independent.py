"""Independent temporal pilot on real held-out WDBC and Wine covariates.

Constructed streams with scheduled coefficient changes, not natural chronology.
Known conditional mean attribution under independent coordinate masks.
Test the exact-law sign detector against both exact-law and unequal-law
equal-mean nulls. The latter is a stress test, NOT a guaranteed sign null.
Bounded mean-null detector uses predictable deterministic norm bounds.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp,expit
from sklearn.datasets import load_breast_cancer,load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from eri_reliability.core import admissibility
P=Path(__file__).resolve().parent

def main():
    rows=[]
    horizon=96; change=48
    for name,data in [('WDBC',load_breast_cancer()),('Wine',load_wine())]:
        y=(data.target==0).astype(int)
        for seed in (501,502,503,504,505):
            tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
            x=StandardScaler().fit(data.data[tr]).transform(data.data)
            model=LogisticRegression(max_iter=2000).fit(x[tr],y[tr])
            w=model.coef_[0]; bias=float(model.intercept_[0])
            rng=np.random.default_rng(seed)
            v=rng.normal(size=len(w));v-=w*(v@w)/(w@w);v/=np.linalg.norm(v)
            wnew=w+.5*np.linalg.norm(w)*v
            def prob(z):
                p=expit(z);return np.stack([1-p,p],axis=-1)
            z=x[te]; ok=admissibility(prob(z@w+bias),prob(z@wnew+bias)).accepted
            z=z[ok]
            if len(z)==0:continue
            for n in (4,16,64):
                for rep in range(30):
                    rr=np.random.default_rng(np.random.SeedSequence([seed,n,rep]))
                    seq=z[rr.integers(len(z),size=horizon)]
                    a=seq*w; b=seq*wnew
                    # Predetermined common bound for each input, across all regimes.
                    B=4*np.maximum(np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1))
                    B=np.maximum(B,1e-12)
                    for condition in ('exact_null','unequal_law_null','scheduled_change'):
                        current=a.copy()
                        if condition=='scheduled_change':current[change:]=b[change:]
                        rho=.25 if condition=='unequal_law_null' else .5
                        def draw(u,p):
                            return (u[:,None,:]*(rr.random((horizon,n,u.shape[1]))<p)/p).mean(1)
                        d1=draw(current,rho)-draw(a,.5)
                        d2=draw(current,rho)-draw(a,.5)
                        q=np.sum(d1*d2,axis=1)/(4*B**2)
                        if np.max(abs(q))>1+1e-10:raise AssertionError('bound')
                        # Under equal means E[q|past,input]=0; q in [-1,1].
                        bets=np.array([.125,.25,.5,1.])
                        h=logsumexp(np.cumsum(bets[:,None]*q-bets[:,None]**2/2,axis=1),axis=0)-np.log(len(bets))
                        # Variance bound using independent averaged differences.
                        # Each endpoint atomic norm <= B, trace covariance <= B^2/n.
                        # E[(D1 dot D2)^2] <= (2 B^2/n)^2 under equal means.
                        variance=1/(4*n*n)
                        l=np.array([.125,.25,.5,1.,2.,4.])
                        be=logsumexp(np.cumsum(l[:,None]*q-variance*(np.expm1(l)-l)[:,None],axis=1),axis=0)-np.log(len(l))
                        g=np.array([.1,.25,.5,.75])
                        sign=logsumexp(np.cumsum(np.log1p(g[:,None]*np.sign(q)),axis=1),axis=0)-np.log(len(g))
                        for method,path in [('hoeffding',h),('bennett',be),('sign',sign)]:
                            hit=np.flatnonzero(path>=np.log(20))
                            first=int(hit[0]+1) if len(hit) else None
                            rows.append(dict(dataset=name,seed=seed,budget=n,repeat=rep,condition=condition,method=method,eligible=int(ok.sum()),candidates=len(ok),alarm=first is not None,first=first,early=first is not None and first<=change,post=first is not None and first>change,delay=first-change if first is not None and first>change and condition=='scheduled_change' else np.nan))
    df=pd.DataFrame(rows);df.to_csv(P/'t_independent_paths.csv',index=False)
    s=df.groupby(['dataset','budget','condition','method']).agg(paths=('alarm','size'),alarms=('alarm','sum'),early=('early','sum'),post=('post','sum'),median_delay=('delay','median')).reset_index()
    s.to_csv(P/'t_independent_summary.csv',index=False)
    print('records',len(df));print(s.to_string(index=False))
if __name__=='__main__':main()
