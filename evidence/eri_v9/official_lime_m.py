"""Official LIME model-evolution follow-up with fixed 50% and full correction.
New seeds and datasets relative to the coordinate-mask pilot; finite-budget
reference estimated from independent calls, not exact ground truth.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_digits,load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from eri_reliability.core import admissibility,directional_distance,quadratic_components,corrected_distance,Components
from eri_reliability.all_replicates import all_components
P=Path(__file__).resolve().parent

def main():
    rows=[]; predictors=[]
    for ds,data in [('Digits',load_digits()),('WDBC',load_breast_cancer())]:
        for seed in (141,142,143):
            tr,te=train_test_split(np.arange(len(data.target)),test_size=.3,stratify=data.target,random_state=seed)
            x=StandardScaler().fit(data.data[tr]).transform(data.data); y=data.target
            rng=np.random.default_rng(seed)
            def fit(s): return MLPClassifier(hidden_layer_sizes=(32,16),max_iter=300,early_stopping=True,random_state=s).fit(x[tr],y[tr])
            a,b=fit(seed),fit(seed+1000)
            ids=rng.choice(te,24,replace=False)
            pa,pb=a.predict_proba(x[ids]),b.predict_proba(x[ids])
            accepted=admissibility(pa,pb).accepted
            selected=ids[accepted][:4]
            predictors.append(dict(dataset=ds,seed=seed,candidates=len(ids),admissible=int(accepted.sum()),evaluated=len(selected),accuracy_a=a.score(x[te],y[te]),accuracy_b=b.score(x[te],y[te])))
            for i in selected:
                label=int(a.predict_proba(x[i:i+1]).argmax())
                for transition,m in [('unchanged',a),('retrained',b)]:
                    for n in (100,250):
                        counter=[0]
                        def call(model,budget):
                            def pred(z):
                                counter[0]+=len(z);return model.predict_proba(z)
                            e=LimeTabularExplainer(x[tr],mode='classification',discretize_continuous=False,feature_selection='none',sample_around_instance=True,random_state=int(rng.integers(0,2**31-1)))
                            exp=e.explain_instance(x[i],pred,labels=(label,),num_features=x.shape[1],num_samples=budget)
                            g=np.zeros(x.shape[1])
                            for k,w in exp.local_exp[label]:g[k]=w
                            return g
                        if transition=='unchanged':
                            ref=0.
                        else:
                            ra=np.array([call(a,n) for _ in range(64)])
                            rb=np.array([call(m,n) for _ in range(64)])
                            ref=float(directional_distance(ra.mean(0),rb.mean(0)))
                        for rep in range(4):
                            start=counter[0]
                            aa=np.array([call(a,n) for _ in range(8)])
                            bb=np.array([call(m,n) for _ in range(8)])
                            cost=counter[0]-start
                            c=quadratic_components(aa[::2],aa[1::2],bb[::2],bb[1::2])
                            point=corrected_distance(Components(*[float(np.mean(t)) for t in (c.N,c.P,c.M,c.Mp)]))
                            vals={'paired':float(point.distance),'averaged':float(directional_distance(aa.mean(0),bb.mean(0)))}
                            for lam in (.5,1.):
                                z=corrected_distance(all_components(aa,bb,lam))
                                vals['all_'+str(int(lam*100))]=float(z.distance)
                                vals['clip_'+str(int(lam*100))]=bool(z.clipped)
                            start=counter[0]
                            vals['pooled']=float(directional_distance(call(a,8*n),call(m,8*n)))
                            rows.append(dict(dataset=ds,seed=seed,pair=int(i),transition=transition,budget=n,repeat=rep,reference=ref,queries=cost,pooled_queries=counter[0]-start,**vals))
    df=pd.DataFrame(rows);df.to_csv(P/'official_lime_m_pairs.csv',index=False)
    pd.DataFrame(predictors).to_csv(P/'official_lime_m_predictors.csv',index=False)
    out=[]; methods=['paired','averaged','all_50','all_100','pooled']
    for key,g in df.groupby(['dataset','transition','budget']):
        h=g[np.isfinite(g[methods+['reference']]).all(axis=1)]
        for method in methods:
            err=h[method]-h.reference
            out.append(dict(dataset=key[0],transition=key[1],budget=key[2],method=method,records=len(g),common=len(h),defined=int(np.isfinite(g[method]).sum()),rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),queries=float(g.pooled_queries.mean() if method=='pooled' else g.queries.mean())))
    summary=pd.DataFrame(out);summary.to_csv(P/'official_lime_m_summary.csv',index=False);print(summary.to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
