"""Matched simulation: all certificates see the same independent calls."""
import csv
from pathlib import Path
import numpy as np
from eri_reliability.certification import certify
from eri_reliability.adaptive_certificate import interval

def main():
    rng=np.random.default_rng(92731); rows=[]
    for signal in (.1,.3,.6,.9):
        for angle in (.1,.5,1.2):
            for n in (32,256,2048):
                truth=2*np.sin(angle/2)
                a=np.array([1.,0.]); b=np.array([np.cos(angle),np.sin(angle)])
                names=('frozen_hoeffding','bounded_hoeffding','bernstein','gram_hoeffding','gram_bernstein','bootstrap')
                stats={k:[] for k in names}
                for trial in range(200):
                    def draw(v): return np.where(rng.random((n,1))<(1+signal)/2,1.,-1.)*v
                    xs=(draw(a),draw(a),draw(b),draw(b))
                    c=certify(*xs,norm_bound=1.,alpha=.05,max_width=.5)
                    intervals={'frozen_hoeffding':(c.lower,c.upper,c.reportable)}
                    for method,gram,name in [('hoeffding',False,'bounded_hoeffding'),('bernstein',False,'bernstein'),('hoeffding',True,'gram_hoeffding'),('bernstein',True,'gram_bernstein')]:
                        lo,hi,valid=interval(*xs,norm_bound=1.,method=method,gram=gram)
                        intervals[name]=(lo,hi,valid and hi-lo<=.5)
                    # Percentile bootstrap of corrected quadratic components.
                    # Invalid draws produce [0,2] envelope rather than silently dropping.
                    from eri_reliability.core import quadratic_components
                    q=quadratic_components(*xs)
                    z=np.stack([q.P,q.M,q.Mp],axis=1)
                    brng=np.random.default_rng(np.random.SeedSequence([6142,int(signal*10),int(angle*10),n,trial]))
                    means=z[brng.integers(n,size=(199,n))].mean(axis=1)
                    p,m,mp=means.T; valid=(m>0)&(mp>0)
                    if valid.all():
                        d=np.sqrt(2-2*np.clip(p/np.sqrt(m*mp),-1,1))
                        lo,hi=np.quantile(d,[.025,.975])
                        intervals['bootstrap']=(lo,hi,hi-lo<=.5)
                    else: intervals['bootstrap']=(0.,2.,False)
                    for name,(lo,hi,report) in intervals.items():
                        stats[name].append((lo-1e-12<=truth<=hi+1e-12,report,hi-lo))
                for name,s in stats.items():
                    x=np.array(s); mask=x[:,1].astype(bool)
                    rows.append(dict(signal=signal,snr=signal**2/(1-signal**2),angle=angle,quadruples=n,method=name,trials=len(x),coverage=x[:,0].mean(),report_rate=mask.mean(),reported_coverage=x[mask,0].mean() if mask.any() else '',mean_width=x[:,2].mean()))
    p=Path(__file__).with_name('adaptive_coverage.csv')
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(p.read_text())
if __name__=='__main__': main()
