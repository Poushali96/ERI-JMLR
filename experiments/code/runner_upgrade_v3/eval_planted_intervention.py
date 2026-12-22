"""Independent *model-reliance* outcome for the planted patch (NEW experiment).

The patch intervention label is computed solely from model predictions, without
any explanation maps. It measures whether reliance on the planted patch changes,
NOT ground-truth human explanation correctness or external deployment utility.
Predeclared threshold: clean patch probability effect >=0.10, perturbed effect
< 50% of clean effect. Report rates and sensitivity to thresholds. Test images
are the same source as existing planted experiment; threshold is not tuned on test.
Requires trained planted-model checkpoints excluded from shared archival ZIP.
"""
import argparse,os,sys,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from eribench.cifar_data import load_cifar10
from eribench.models import load_for_attribution
from eribench.explainers import Explainers
from eribench.planted import plant
from eribench import protocol as P

p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--n',type=int,default=300)
p.add_argument('--draws',type=int,default=4);p.add_argument('--bs',type=int,default=4)
p.add_argument('--sigmas',default='0.03,0.10');p.add_argument('--checkpoint-root',default=os.path.expanduser('~/eri-runs/planted'))
p.add_argument('--out',default='results/intervention_v3');p.add_argument('--n-samples',type=int,default=16)
p.add_argument('--explainers',default='Saliency,GradxInput,IG,SmoothGrad,GradientSHAP')
p.add_argument('--ig-steps',type=int,default=16);p.add_argument('--internal-bs',type=int,default=16)
p.add_argument('--min-effect',type=float,default=.10);p.add_argument('--loss-fraction',type=float,default=.50)
a=p.parse_args();assert a.bs>0 and a.draws>0 and 0<a.loss_fraction<1
checkpoint=Path(a.checkpoint_root)/f'seed{a.seed}'/'model.pt'
if not checkpoint.is_file(): raise FileNotFoundError(f'needed trained checkpoint: {checkpoint}')
dev=torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(2700+a.seed)
data=load_cifar10(dev)
model=load_for_attribution(str(checkpoint),dev)
raw=data['x_test'][:2000]
patched,py,mask=plant(raw,data['y_test'][:2000],seed=7)
with torch.no_grad():
    pred=torch.cat([model(patched[k:k+64]).argmax(1) for k in range(0,len(patched),64)])
keep=torch.nonzero(pred==py).flatten()[:a.n]
if not len(keep):raise RuntimeError('no correctly predicted patch samples')
X,NAT,M=patched[keep],raw[keep],mask[keep]
with torch.no_grad():
    y=model(X).argmax(1)
background=data['x_train'][torch.as_tensor(np.random.RandomState(779).permutation(45000)[:64],device=dev)]
root=Path(a.out)/f'seed{a.seed}';root.mkdir(parents=True,exist_ok=True)
for nm in a.explainers.split(','):
    nm=nm.strip();dest=root/(nm+'.csv')
    if dest.exists():print('SKIP',dest,flush=True);continue
    E=Explainers(model,background,seed=a.seed,n_samples=a.n_samples,ig_steps=a.ig_steps,internal_bs=a.internal_bs)
    g=torch.Generator().manual_seed(333+a.seed)
    rows=[]
    for j in range(0,len(keep),a.bs):
        x=X[j:j+a.bs]; natural=NAT[j:j+a.bs];m=M[j:j+a.bs];t=y[j:j+a.bs]
        with torch.no_grad():
            p0=torch.softmax(model(x),1); p0nat=torch.softmax(model(natural),1)
            q0=p0.gather(1,t[:,None]).squeeze(1); qnat=p0nat.gather(1,t[:,None]).squeeze(1)
            effect0=(q0-qnat).cpu()
        A=E(nm,x,t);an=A.flatten(1).norm(dim=1).detach().cpu()
        for sig in [float(s) for s in a.sigmas.split(',')]:
            for draw in range(a.draws):
                noise=torch.randn(x.shape,generator=g).to(dev)
                xp=(x+sig*noise).clamp(0,1)
                # Same noise outside and inside patch, but inside patch replace
                # with the original natural image. Thus intervention differs
                # only in planted patch content, even after input noise.
                natp=(natural+sig*noise).clamp(0,1)
                cut=torch.where(m.bool(),natp,xp)
                with torch.no_grad():
                    p1=torch.softmax(model(xp),1);pcut=torch.softmax(model(cut),1)
                effect1=(p1.gather(1,t[:,None])-pcut.gather(1,t[:,None])).squeeze(1).cpu()
                adm,conf,js=P.admissible(p0,p1,t)
                bmap=E(nm,xp,t)
                rawchange=P.raw_distance(A,bmap).detach().cpu()
                d=P.eri_distance(A,bmap).detach().cpu()
                for k in range(len(x)):
                    v0=float(effect0[k]);v1=float(effect1[k]);eligible=(v0>=a.min_effect)
                    fail=int(eligible and (v1<a.loss_fraction*v0))
                    rows.append({'seed':a.seed,'explainer':nm,'img':int(keep[j+k]),'sigma':sig,'draw':draw,
                      'admissible':int(adm[k]),'conf_change':float(conf[k]),'js_nats':float(js[k]),
                      'clean_patch_effect':v0,'pert_patch_effect':v1,'initially_patch_reliant':int(eligible),
                      'oracle_reliance_drop':fail,'raw':float(rawchange[k]),
                      'norm_relative':float(rawchange[k]/an[k].clamp_min(1e-12)),
                      'eri_directional':float(d[k])})
    df=pd.DataFrame(rows)
    tmp=dest.with_suffix('.tmp');df.to_csv(tmp,index=False);os.replace(tmp,dest)
    valid=df[(df.admissible==1)&(df.initially_patch_reliant==1)]
    print('FINISHED',dest,'valid=',len(valid),'outcome=',int(valid.oracle_reliance_drop.sum()),flush=True)
print('INTERVENTION_DONE',a.seed)
