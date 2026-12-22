"""Matched-pair ImageNetV2 ERI ablation (new runs, NOT part of archived evidence).

Run from ERI-Bench-v2 repository root, with PYTHONPATH=. . All distances use
identical image/perturbation/target pairs, regardless of score and explainer.
Saves one row per proposed pair including rejected pairs and their reasons.
Never overwrites archived results/imagenet files.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ap=argparse.ArgumentParser()
ap.add_argument('--model',default='resnet50',choices=['resnet50','densenet121','convnext_tiny','swin_t','vit_b_16'])
ap.add_argument('--n',type=int,default=150)
ap.add_argument('--seed',type=int,default=1)
ap.add_argument('--bs',type=int,default=4)
ap.add_argument('--draws',type=int,default=5)
ap.add_argument('--sigma',type=float,default=0.03)
ap.add_argument('--ig-steps',type=int,default=16)
ap.add_argument('--internal-bs',type=int,default=16)
ap.add_argument('--n-samples',type=int,default=16)
ap.add_argument('--explainers',default='Saliency,GradxInput,IG,SmoothGrad,GradientSHAP')
ap.add_argument('--out',default='results/matched_v3')
ap.add_argument('--overwrite',action='store_true')
a=ap.parse_args()
if a.n<1 or a.bs<1 or a.draws<1 or a.internal_bs<a.bs or a.sigma<=0: ap.error('positive n/bs/draws/sigma required; internal-bs >= bs')
from eribench.imagenet import load_model,load_images,labels
from eribench.explainers import Explainers
from eribench import protocol as P

dev=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(202701+a.seed)
model=load_model(a.model,dev)
X,ids,bg=load_images(a.n,dev,seed=a.seed)
true_labels=labels(ids)
settings={'model':a.model,'n':a.n,'seed':a.seed,'bs':a.bs,'draws':a.draws,'sigma':a.sigma,'ig_steps':a.ig_steps,'internal_bs':a.internal_bs,'n_samples':a.n_samples,'explainers':a.explainers,'data':'ImageNetV2 matched-frequency','filter':'same predicted class; |pclass-pclass_prime|<=0.15; JS<=0.03 nats','backend':str(dev)}
root=Path(a.out)/a.model/f'seed{a.seed}'/f'sigma_{a.sigma:.4f}'
root.mkdir(parents=True,exist_ok=True)
(root/'manifest.json').write_text(json.dumps(settings,indent=2)+'\n')

# Each explainer deliberately restarts the perturbation RNG. Thus for a fixed
# batch size and the same image order, all explainers use the SAME noisy x'.
for name in a.explainers.split(','):
    name=name.strip()
    if not name: continue
    if name not in Explainers.names: raise ValueError(f'unknown explainer {name}')
    dest=root/(name+'.csv')
    if dest.exists() and not a.overwrite:
        print('SKIP existing',dest,flush=True)
        continue
    t0=time.time(); rows=[]
    E=Explainers(model,bg,seed=a.seed,n_samples=a.n_samples,ig_steps=a.ig_steps,internal_bs=a.internal_bs)
    g=torch.Generator(device='cpu').manual_seed(a.seed*31+5)
    for j in range(0,a.n,a.bs):
        x=X[j:j+a.bs]; B=len(x)
        with torch.no_grad():
            pp=torch.softmax(model(x),1);target=pp.argmax(1)
        A=E(name,x,target)
        sn=P.eri_distance(A,E(name,x,target)).detach().cpu().numpy() if name in E.stochastic else np.zeros(B)
        norm=A.flatten(1).norm(dim=1).detach().cpu()
        for r in range(a.draws):
            noise=torch.randn(x.shape,generator=g).to(dev)
            xs=(x+a.sigma*noise).clamp_(0,1)
            with torch.no_grad(): qp=torch.softmax(model(xs),1)
            adm,dp,js=P.admissible(pp,qp,target)
            Bmap=E(name,xs,target)
            raw=P.raw_distance(A,Bmap).detach().cpu()
            directional=P.eri_distance(A,Bmap).detach().cpu()
            norm_rel=raw/norm.clamp_min(1e-12)
            for i in range(B):
                rows.append({'model':a.model,'explainer':name,'seed':a.seed,'sigma':a.sigma,
                  'image_id':int(ids[j+i]),'draw':int(r),'label':int(true_labels[j+i]),
                  'predicted_class':int(target[i]),'correct':int(target[i]==true_labels[j+i]),
                  'same_class':int(qp[i].argmax()==target[i]),'admissible':int(adm[i]),
                  'conf_change':float(dp[i]),'js_nats':float(js[i]),
                  'raw':float(raw[i]),'norm_relative':float(norm_rel[i]),
                  'eri_directional':float(directional[i]),'attr_norm':float(norm[i]),
                  'self_noise':float(sn[i]),'n_samples':a.n_samples})
        if j==0: print(f'{a.model}/{name} first batch done: {time.time()-t0:.1f}s',flush=True)
    df=pd.DataFrame(rows)
    if len(df)!=a.n*a.draws:raise RuntimeError(f'bad row count {len(df)} vs {a.n*a.draws}')
    temp=dest.with_suffix('.tmp')
    df.to_csv(temp,index=False);os.replace(temp,dest)
    print(f'FINISHED {dest}: {len(df)} pairs, {int(df.admissible.sum())} admissible, {len(df.groupby("image_id"))} images',flush=True)
print('MATCHED_IMAGENET_DONE',a.model,a.seed,a.sigma,flush=True)
