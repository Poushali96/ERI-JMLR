"""Equal-compute accuracy vs independent high-budget reference (ref_d = corrected at n_ref=256 pooled).
Error = |estimate - ref_d|, averaged over reps per image; image-cluster bootstrap 2000; Holm over cells."""
import glob, json, numpy as np, pandas as pd
rng=np.random.default_rng(0); out=[]
for f in sorted(glob.glob('results/imagenet_reference/*/*.csv')):
    df=pd.read_csv(f)
    for n,g in df.groupby('n'):
        g=g.copy()
        g['e_corr']=(g.d_corr-g.ref_d).abs(); g['e_2n']=(g.d_one_2n-g.ref_d).abs(); g['e_avg']=(g.d_avg-g.ref_d).abs()
        im=g.groupby('image_id')[['e_corr','e_2n','e_avg','refA_d','refB_d']].mean().dropna()
        diff=(im.e_2n-im.e_corr).values; B=np.array([rng.choice(diff,len(diff)).mean() for _ in range(2000)])
        p=min(1,2*min((B<=0).mean(),(B>=0).mean())+1/2000)
        out.append(dict(model=g.model.iloc[0],expl=g.explainer.iloc[0],n=n,images=len(im),
            err_corr=im.e_corr.mean(),err_one_2n=im.e_2n.mean(),err_avg=im.e_avg.mean(),
            ref_halves_gap=(im.refA_d-im.refB_d).abs().mean(),gain=diff.mean(),
            ci_lo=np.quantile(B,.025),ci_hi=np.quantile(B,.975),p=p,
            undefined=g.undefined.mean(),clipped=g.clipped.mean()))
t=pd.DataFrame(out); o=np.argsort(t.p.values); m=len(t); ph=np.zeros(m); run=0
for k,i in enumerate(o): run=max(run,min(1,(m-k)*t.p.values[i])); ph[i]=run
t['p_holm']=ph; t.to_csv('results/tables/reference_accuracy/summary.csv',index=False)
pd.set_option('display.width',250); print(t.round(3).to_string())
