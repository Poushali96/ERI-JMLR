"""Real trained-model integration smoke tests, separate from paper evidence.

WDBC: held-out S/D/M and a constructed exact-copy R control.
Diabetes dataset is NOT used for T: the temporal example instead uses
the chronological sunspot series bundled with statsmodels. Training precedes
test chronologically. No claims of general scientific validity or superiority.
"""
import json
from pathlib import Path
import argparse
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from eri_bench.axes import stability, redundancy, distribution, model_evolution, temporal
from eri_bench.explainers import LimeAdapter, collect_replicates

def run():
    x,y=load_breast_cancer(return_X_y=True)
    tr,te,yt,ye=train_test_split(x,y,stratify=y,test_size=.25,random_state=42)
    scaler=StandardScaler().fit(tr)
    tr,te=scaler.transform(tr),scaler.transform(te)
    old=LogisticRegression(max_iter=2000,C=1).fit(tr,yt)
    new=LogisticRegression(max_iter=2000,C=.1).fit(tr,yt)
    x=te[:24]; p=old.predict_proba(x); target=p.argmax(1)
    rng=np.random.default_rng(41)
    delta=rng.normal(size=x.shape)
    delta=.05*delta/np.linalg.norm(delta,axis=1,keepdims=True)
    shifted=x.copy(); shifted[:,0:3]*=.5
    opts=dict(estimator="all_replicates",shrinkage=1.)
    cost=0; seed=100
    def maps(model,train,inputs,targets):
        nonlocal cost,seed
        seed+=1
        a,c=collect_replicates(LimeAdapter(train,model.predict_proba,num_samples=150),inputs,targets,replicates=4,seed=seed)
        cost+=int(c.sum())
        return a
    a=maps(old,tr,x,target)
    r={}
    r["S"]=stability(a,maps(old,tr,x+delta,target),p,old.predict_proba(x+delta),epsilon=.0500001,input_distances=np.linalg.norm(delta,axis=1),**opts)
    r["D"]=distribution(a,maps(old,tr,shifted,target),p,old.predict_proba(shifted),shift="attenuate first three standardized coordinates",**opts)
    r["M"]=model_evolution(a,maps(new,tr,x,target),p,new.predict_proba(x),input_ids_before=list(range(len(x))),input_ids_after=list(range(len(x))),**opts)
    # A trained logistic score with duplicated first coordinate. Two equivalent
    # parameterizations redistribute credit without changing predictions on the copy manifold.
    z=np.column_stack([x,x[:,0]])
    w=old.coef_[0]
    sign=np.where(target==1,1.,-1.)
    ref=np.column_stack([x*w, np.zeros(len(x))])*sign[:,None]
    mixed=ref.copy(); mixed[:,-1]=mixed[:,0]; mixed[:,0]=0.
    logit=old.decision_function(x)
    np.testing.assert_allclose(ref.sum(1)*sign+old.intercept_[0],logit,atol=1e-10)
    np.testing.assert_allclose(mixed.sum(1)*sign+old.intercept_[0],logit,atol=1e-10)
    groups=((0,z.shape[1]-1),)+tuple((j,) for j in range(1,z.shape[1]-1))
    r["R"]=redundancy(np.repeat(ref[:,None,:],4,1),np.repeat(mixed[:,None,:],4,1),p,p,groups=groups,alpha_mix=1.,**opts)
    assert abs(r["R"].result.eri-1)<1e-6
    # Chronological annual sunspot observations: predict above-training-median
    # next-year activity from previous three observations. Fixed model.
    from statsmodels.datasets import sunspots
    series=np.asarray(sunspots.load_pandas().data["SUNACTIVITY"],float)
    lag=np.array([series[i-3:i] for i in range(3,len(series))])
    future=series[3:]; split=200
    threshold=np.median(future[:split]); labels=(future>threshold).astype(int)
    sc=StandardScaler().fit(lag[:split])
    train=sc.transform(lag[:split]); test=sc.transform(lag[split:])
    tm=LogisticRegression(max_iter=2000).fit(train,labels[:split])
    tx=test[:24]; tp=tm.predict_proba(tx)
    # Use class-1 signed logit contributions consistently for every observation.
    # Admissibility still excludes changes in predicted class.
    g=tx*tm.coef_[0]
    r["T"]=temporal(np.repeat(g[:,None,:],4,1),tp,subjects=["sunspots"]*len(tx),times=list(range(split,split+len(tx))),**opts)
    assert r["T"].result.candidates==len(tx)-1
    for k,v in r.items():
        assert v.axis==k
        assert v.result.admissible>0, k
        assert v.result.defined>0, k
    return dict(protocol="real-model integration smoke tests; not paper results",lime_forward_rows=cost,
        wdbc_test_accuracy=float(old.score(te,ye)),sunspot_test_accuracy=float(tm.score(test,labels[split:])),
        axes={k:v.to_dict() for k,v in r.items()})

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="real_axes.json")
    args=parser.parse_args()
    result=run()
    Path(args.out).write_text(json.dumps(result,allow_nan=False,indent=2))
    print(json.dumps(result,allow_nan=False,indent=2))
