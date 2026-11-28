"""Official LIME pilot; fixed-budget local coefficient population, not infinite-budget LIME."""
from pathlib import Path
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_digits, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from scipy.spatial.distance import jensenshannon
from threadpoolctl import threadpool_limits
P=Path(__file__).resolve().parent
def distance(a,b):
    na,nb=np.linalg.norm(a),np.linalg.norm(b)
    return np.linalg.norm(a/na-b/nb) if min(na,nb)>0 else np.nan
def main():
    rows=[]; coverage=[]
    for ds,data in [('Digits',load_digits()),('WDBC',load_breast_cancer())]:
        for seed in (83,84):
            tr,te=train_test_split(np.arange(len(data.target)),test_size=.3,stratify=data.target,random_state=seed)
            x=StandardScaler().fit(data.data[tr]).transform(data.data)
            rng=np.random.default_rng(seed)
            m=MLPClassifier(hidden_layer_sizes=(64,32),max_iter=300,early_stopping=True,random_state=seed).fit(x[tr],data.target[tr])
            ids=rng.choice(te,20,replace=False); a=x[ids]; b=a+rng.normal(0,.2,a.shape)
            p,q=m.predict_proba(a),m.predict_proba(b); c=p.argmax(1)
            ok=(c==q.argmax(1))&(abs(p[np.arange(20),c]-q[np.arange(20),c])<=.15)&(jensenshannon(p,q,axis=1)**2<=.03)
            ix=np.flatnonzero(ok)[:3]
            coverage.append(dict(dataset=ds,seed=seed,candidates=20,admissible=int(ok.sum()),evaluated=len(ix),accuracy=m.score(x[te],data.target[te])))
            for i in ix:
                count=[0]
                def predict(z):
                    count[0]+=len(z)
                    return m.predict_proba(z)
                def call(v,n):
                    e=LimeTabularExplainer(x[tr],mode='classification',discretize_continuous=False,feature_selection='none',sample_around_instance=True,random_state=int(rng.integers(0,2**31-1)))
                    exp=e.explain_instance(v,predict,labels=(int(c[i]),),num_features=x.shape[1],num_samples=n)
                    g=np.zeros(x.shape[1])
                    for k,w in exp.local_exp[int(c[i])]: g[k]=w
                    return g
                for n in (100,250,500):
                    ra=np.array([call(a[i],n) for _ in range(20)]); rb=np.array([call(b[i],n) for _ in range(20)])
                    u,v=ra.mean(0),rb.mean(0); ref=distance(u,v)
                    snr=min(u@u/(ra.var(0,ddof=1).sum()+1e-30),v@v/(rb.var(0,ddof=1).sum()+1e-30))
                    for rep in range(8):
                        start=count[0]
                        g,h,j,k=call(a[i],n),call(a[i],n),call(b[i],n),call(b[i],n)
                        qc=count[0]-start; mm,mp=g@h,j@k; valid=mm>0 and mp>0
                        cos=(g+h)@(j+k)/4/np.sqrt(mm*mp) if valid else np.nan
                        dc=np.sqrt(2-2*np.clip(cos,-1,1)); avg=distance((g+h)/2,(j+k)/2)
                        start=count[0]; pool=distance(call(a[i],2*n),call(b[i],2*n)); qp=count[0]-start
                        rows.append(dict(dataset=ds,seed=seed,pair=int(ids[i]),budget=n,repeat=rep,reference=ref,snr=snr,corrected=dc,defined=valid,clipped=valid and abs(cos)>1,averaged=avg,pooled=pool,queries_corrected=qc,queries_pooled=qp))
    df=pd.DataFrame(rows)
    df.to_csv(P/'official_lime_pairs.csv',index=False);pd.DataFrame(coverage).to_csv(P/'official_lime_predictors.csv',index=False)
    out=[]
    for (ds,n),g in df.groupby(['dataset','budget']):
        h=g[g.defined & np.isfinite(g.reference)&np.isfinite(g.averaged)&np.isfinite(g.pooled)]
        out.append(dict(dataset=ds,budget=n,records=len(g),common=len(h),snr_median=g.snr.median(),undefined_rate=1-g.defined.mean(),clip_rate=g.clipped.mean(),corrected_rmse=np.sqrt(np.mean((h.corrected-h.reference)**2)),averaged_rmse=np.sqrt(np.mean((h.averaged-h.reference)**2)),pooled_rmse=np.sqrt(np.mean((h.pooled-h.reference)**2)),corrected_queries=g.queries_corrected.mean(),pooled_queries=g.queries_pooled.mean()))
    pd.DataFrame(out).to_csv(P/'official_lime_summary.csv',index=False)
    print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1): main()
