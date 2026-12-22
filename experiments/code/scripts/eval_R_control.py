import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eribench import protocol as P
torch.set_default_dtype(torch.float64); T=0.1
def lse(a,b): return T*torch.logsumexp(torch.stack([a/T,b/T],1),1)
MODELS={'W':lambda x:2*lse(x[:,0],x[:,1])+x[:,3]-x[:,4],
        'C':lambda x:2*lse(x[:,1],x[:,2])+x[:,3]-x[:,4],
        'L':lambda x:x[:,0]+x[:,1]+x[:,3]-x[:,4]}
def probs(f,x): z=f(x); return torch.softmax(torch.stack([torch.zeros_like(z),z],1),1)
def grad(f,x):
    x=x.clone().requires_grad_(True); g,=torch.autograd.grad(f(x).sum(),x); return g
def explain(name,f,x,gen):
    if name=='Saliency': return grad(f,x)
    if name=='GxI': return grad(f,x)*x
    if name=='IG':
        s=sum(grad(f,x*k/32) for k in range(1,33))/32; return s*x
    if name=='Random': return torch.randn(x.shape,generator=gen)
def C(x,a): x=x.clone(); x[:,1]=(1-a)*x[:,1]+a*x[:,0]; return x
def proj(g): g=g.clone(); g[:,0]=g[:,0]+g[:,1]; g[:,1]=0; return g
rows=[]
for seed in range(5):
    gen=torch.Generator().manual_seed(seed); X=torch.randn(2000,10,generator=gen)
    for m,f in MODELS.items():
        x1=C(X,1.0); p1=probs(f,x1); tgt=p1.argmax(1)
        for ex in ['Saliency','GxI','IG','Random']:
            g1=explain(ex,f,x1,gen)
            for a in [0.0,0.5,0.9]:
                xa=C(X,a); pa=probs(f,xa); ga=explain(ex,f,xa,gen)
                adm,_,_=P.admissible(p1,pa,tgt)
                dp=P.eri_distance(proj(ga),proj(g1)); du=P.eri_distance(ga,g1)
                rows+= [dict(seed=seed,model=m,explainer=ex,alpha=a,i=i,admissible=bool(adm[i]),d_proj=float(dp[i]),d_unproj=float(du[i])) for i in range(len(X))]
os.makedirs('results/R_control',exist_ok=True); pd.DataFrame(rows).to_csv('results/R_control/raw.csv',index=False); print('done',len(rows))
