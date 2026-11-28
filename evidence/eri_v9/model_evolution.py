"""Independent model evolution pilot, separate from frozen v7 checkpoint study.

Analytic function-preserving and dependence-changing controls plus independent
retraining. Logistic predictors on real WDBC and Wine data; exact logit
gradient-times-input reference and bounded stochastic coordinate subsampling.
This is a controlled explainer noise model, not official LIME/SHAP replication.
"""
import csv
from pathlib import Path
import numpy as np
from sklearn.datasets import load_breast_cancer,load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from eri_reliability.core import admissibility,quadratic_components,corrected_distance,directional_distance
from eri_reliability.certification import certify
from eri_reliability.adaptive_certificate import interval

def main():
    rows=[]
    for name,data in [('WDBC',load_breast_cancer()),('Wine',load_wine())]:
        # Binary task, fixed class definition.
        y=(data.target==0).astype(int)
        for seed in (101,102,103,104,105):
            tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
            scaler=StandardScaler().fit(data.data[tr]); x=scaler.transform(data.data)
            rng=np.random.default_rng(seed)
            a=LogisticRegression(max_iter=2000).fit(x[tr],y[tr])
            perm=rng.permutation(tr); sub=perm[:int(.8*len(tr))]
            b=LogisticRegression(max_iter=2000).fit(x[sub],y[sub])
            w=a.coef_[0]; w2=b.coef_[0]; bias=float(a.intercept_[0]); bias2=float(b.intercept_[0])
            # Fixed perturbation, independent of test examples, size relative to training fit.
            direction=rng.normal(size=len(w)); direction-=w*(direction@w)/(w@w)
            direction/=np.linalg.norm(direction)
            ids=rng.choice(te,min(32,len(te)),replace=False)
            for transition,wnew,bnew in [('unchanged',w,bias),('reparameterized',(2*w)/2,bias),('retrained',w2,bias2),('dependence_025',w+.25*np.linalg.norm(w)*direction,bias),('dependence_050',w+.5*np.linalg.norm(w)*direction,bias)]:
                def prob(z):
                    p=1/(1+np.exp(-np.clip(z,-700,700)));return np.stack([1-p,p],axis=-1)
                p=prob(x[ids]@w+bias); q=prob(x[ids]@wnew+bnew)
                ok=admissibility(p,q).accepted
                for idx,i in enumerate(ids):
                    u=x[i]*w; v=x[i]*wnew
                    if p[idx].argmax()==0: u=-u;v=-v
                    if min(np.linalg.norm(u),np.linalg.norm(v))<=1e-12: continue
                    # Deterministic bound from fixed model/input and known mask probability.
                    # All draws use Bernoulli coordinate subsampling with unbiased scaling.
                    rho=.5; B=max(np.linalg.norm(u),np.linalg.norm(v))/rho
                    truth=float(directional_distance(u,v))
                    for n in (32,256):
                        for rep in range(4):
                            def draw(z): return z*(rng.random((n,len(z)))<rho)/rho
                            xs=(draw(u),draw(u),draw(v),draw(v))
                            c=quadratic_components(*xs)
                            from eri_reliability.core import Components
                            P,M,Mp=[float(np.mean(t)) for t in (c.P,c.M,c.Mp)]
                            point=corrected_distance(Components(M+Mp-2*P,P,M,Mp))
                            avg=float(directional_distance((xs[0]+xs[1]).mean(0),(xs[2]+xs[3]).mean(0)))
                            h=certify(*xs,norm_bound=B*(1+1e-12)); lo,hi,valid=interval(*xs,norm_bound=B,gram=True)
                            rows.append(dict(dataset=name,seed=seed,pair=int(i),transition=transition,accepted=bool(ok[idx]),quadruples=n,repeat=rep,truth=truth,averaged=avg,corrected=float(point.distance),clipped=bool(point.clipped),hoeffding_hit=h.lower-1e-12<=truth<=h.upper+1e-12,hoeffding_width=h.upper-h.lower,hoeffding_report=h.reportable,gram_hit=lo-1e-12<=truth<=hi+1e-12,gram_width=hi-lo,gram_report=valid and hi-lo<=.5))
    p=Path(__file__).with_name('model_evolution.csv')
    with p.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    print('records',len(rows))
    for name in ('WDBC','Wine'):
        for transition in ('unchanged','reparameterized','retrained','dependence_025','dependence_050'):
            for n in (32,256):
                g=[r for r in rows if r['dataset']==name and r['transition']==transition and r['quadruples']==n]
                h=[r for r in g if r['accepted']]
                if not h: continue
                finite=[r for r in h if np.isfinite(r['corrected'])]
                print(name,transition,n,'coverage',len(h)/len(g),'truth',np.mean([r['truth'] for r in h]),'defined',len(finite)/len(h),'rmse_corrected',np.sqrt(np.mean([(r['corrected']-r['truth'])**2 for r in finite])) if finite else np.nan,'rmse_average',np.sqrt(np.mean([(r['averaged']-r['truth'])**2 for r in finite])) if finite else np.nan,'gram_coverage',np.mean([r['gram_hit'] for r in h]),'gram_report',np.mean([r['gram_report'] for r in h]),'hoeffding_report',np.mean([r['hoeffding_report'] for r in h]))
if __name__=='__main__': main()
