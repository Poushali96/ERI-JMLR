import numpy as np, pandas as pd
rng=np.random.default_rng(0); d=pd.read_csv('results/R_control/raw.csv'); out=[]
for (m,ex,a),g in d.groupby(['model','explainer','alpha']):
    ad=g[g.admissible]; P_=ad.d_proj.values; U=ad.d_unproj.values
    B=[];
    for _ in range(1000):
        k=rng.integers(0,len(P_),len(P_)); B.append(P_[k].mean()/U[k].mean())
    out.append(dict(model=m,explainer=ex,alpha=a,coverage=g.admissible.mean(),D_proj=P_.mean(),D_unproj=U.mean(),r=P_.mean()/U.mean(),r_lo=np.quantile(B,.025),r_hi=np.quantile(B,.975)))
t=pd.DataFrame(out); t.to_csv('results/tables/R_control.csv',index=False)
pd.set_option('display.width',200); print(t.round(3).to_string(index=False))
c=t[t.explainer.isin(['Saliency','GxI','IG'])&t.alpha.isin([0.0,0.5])].set_index(['explainer','alpha','model'])
P1=(c.xs('W',level='model').r_hi<0.5); P2=(c.xs('C',level='model').r_lo>0.8); P3=(c.xs('W',level='model').r_hi<c.xs('C',level='model').r_lo)
print('P1',P1.to_dict());print('P2',P2.to_dict());print('P3',P3.to_dict())
