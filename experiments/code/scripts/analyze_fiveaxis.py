"""Cached five-axis analysis (see ANALYSIS_PLAN_fiveaxis.md). No GPU."""
import glob, numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
rng=np.random.default_rng(0); O='results/tables/fiveaxis/'
STO={'SmoothGrad','GradientSHAP','DeepSHAP','Random'}
def cboot(df,col,cl='seed',B=1000):
    g=df.groupby(cl)[col].mean(); v=g.values
    if len(v)<2: return np.nan,np.nan
    b=[rng.choice(v,len(v)).mean() for _ in range(B)]; return np.quantile(b,.025),np.quantile(b,.975)
def load(pat): return pd.concat(pd.read_csv(f) for f in glob.glob(pat))
# ---- R
R=load('results/har/seed*/R.csv'); R=pd.concat([R,load('results/eeg/seed*/R.csv')])
rows=[]
for (ds,ex,a),g in R.groupby(['dataset','explainer','alpha']):
    ad=g[g.admissible]; lo,hi=cboot(ad,'d_projected')
    rows.append(dict(dataset=ds,explainer=ex,alpha=a,coverage=g.admissible.mean(),D_proj=ad.d_projected.mean(),ci_lo=lo,ci_hi=hi,D_unproj=ad.d_unprojected.mean(),gap=(ad.d_unprojected-ad.d_projected).mean()))
r=pd.DataFrame(rows); r.to_csv(O+'R.csv',index=False)
w=r.pivot_table(index=['dataset','explainer'],columns='alpha',values='D_proj')
print('R share Delta(0.9)<Delta(0):',(w[0.9]<w[0.0]).mean(),' monotone 0>0.5>0.9:',((w[0.0]>w[0.5])&(w[0.5]>w[0.9])).mean())
# ---- S self-noise per dataset x explainer
S=pd.concat([load('results/har/seed*/S.csv'),load('results/eeg/seed*/S.csv')])
sn=S.groupby(['dataset','explainer']).self_noise.mean()
# ---- T
T=pd.concat([load('results/har/seed*/T.csv'),load('results/eeg/seed*/T.csv')]); rows=[]
for (ds,ex),g in T.groupby(['dataset','explainer']):
    ad=g[g.admissible].copy(); lo,hi=cboot(ad,'d'); rho=spearmanr(ad.d,ad.input_change)[0] if ad.d.std()>0 else np.nan
    q=pd.qcut(ad.input_change,3,labels=['low','mid','high']); tq=ad.groupby(q,observed=True).d.mean()
    D=ad.d.mean(); s=sn.get((ds,ex),0.0)
    rows.append(dict(dataset=ds,explainer=ex,coverage=g.admissible.mean(),D_T=D,ci_lo=lo,ci_hi=hi,ERI_T=1/(1+D),med_input_change=ad.input_change.median(),
        rho_d_input=rho,D_low=tq.get('low'),D_high=tq.get('high'),self_noise=s,SN_ratio=s/D if D>0 else np.nan))
t=pd.DataFrame(rows); t.to_csv(O+'T.csv',index=False)
# ---- D (CIFAR)
F=load('results/cifar/seed*/final_*.csv'); F['cov']=F.n_adm/F.n_draws; rows=[]
for (ex,tr),g in F.groupby(['explainer','transform']):
    ad=g[g.n_adm>0]; lo,hi=cboot(ad,'delta_adm')
    rows.append(dict(explainer=ex,transform=tr,coverage=g['cov'].mean(),D=ad.delta_adm.mean(),ci_lo=lo,ci_hi=hi,ERI=1/(1+ad.delta_adm.mean()),self_noise=g.self_noise.mean(),SN_ratio=g.self_noise.mean()/ad.delta_adm.mean()))
d=pd.DataFrame(rows); d.to_csv(O+'D.csv',index=False)
pv=d[~d.explainer.isin(['Random','Constant'])].pivot(index='explainer',columns='transform',values='D')
print('Kendall tau of D-transform ranking vs S_gauss_0.03:'); print({c:round(kendalltau(pv['S_gauss_0.03'],pv[c])[0],2) for c in pv if c.startswith('D_')})
# ---- M
rows=[]
Mc=load('results/cifar/seed*/modelevo_*.csv'); Mc['dataset']='CIFAR-10'
Mt=pd.concat([load('results/har/seed*/M.csv'),load('results/eeg/seed*/M.csv')])
for M in [Mc,Mt]:
    for (ds,ex),g in M.groupby(['dataset','explainer']):
        ad=g[g.admissible]; lo,hi=cboot(ad,'d')
        rho=spearmanr(ad.d,ad.js)[0] if ad.d.std()>0 else np.nan
        tr=ad.groupby(['seed','epoch_from'])[['d','js']].mean(); rt=spearmanr(tr.d,tr.js)[0] if tr.d.std()>0 else np.nan
        # seed-level bootstrap of pair-level rho
        rs=[spearmanr(x.d,x.js)[0] for _,x in ad.groupby('seed') if x.d.std()>0]
        rows.append(dict(dataset=ds,explainer=ex,coverage=g.admissible.mean(),D_M=ad.d.mean(),ci_lo=lo,ci_hi=hi,rho_pair=rho,rho_pair_seed_min=min(rs) if rs else np.nan,rho_pair_seed_max=max(rs) if rs else np.nan,rho_transition=rt,stochastic=ex in STO))
m=pd.DataFrame(rows); m.to_csv(O+'M.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
for n,x in [('R',r),('T',t),('D',d),('M',m)]: print('====',n); print(x.round(3).to_string(index=False))
