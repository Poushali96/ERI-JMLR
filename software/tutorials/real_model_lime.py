"""Real-model ERI-S tutorial on held-out sklearn breast cancer data.

Demonstrates official LIME and matched calls, not a clinical evaluation.
The perturbation radius is in standardized feature coordinates.
"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from eri_bench.explainers import LimeAdapter
from eri_bench.benchmark import benchmark_pairs
from eri_bench.reporting import to_csv,to_html

def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    x,y=load_breast_cancer(return_X_y=True)
    a,b,ya,yb=train_test_split(x,y,test_size=.25,random_state=42,stratify=y)
    scaler=StandardScaler().fit(a)
    train=scaler.transform(a); test=scaler.transform(b)
    model=LogisticRegression(max_iter=2000,random_state=42).fit(train,ya)
    original=test[:12]
    rng=np.random.default_rng(43)
    delta=rng.normal(size=original.shape)
    delta=.05*delta/np.linalg.norm(delta,axis=1,keepdims=True)
    perturbed=original+delta
    p=model.predict_proba(original); q=model.predict_proba(perturbed)
    adapter=LimeAdapter(train,model.predict_proba,num_samples=100)
    r=benchmark_pairs(adapter,adapter,original,perturbed,p,q,p.argmax(1),
        protocol="S: WDBC standardized L2 radius .05, logistic regression, LIME",
        replicates=4,seed=44)
    (out/"report.json").write_text(r.to_json())
    (out/"report.csv").write_text(to_csv(r))
    (out/"report.html").write_text(to_html(r))
    print(r.to_json())
    return r

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="tutorial-output")
    run(parser.parse_args().out)
