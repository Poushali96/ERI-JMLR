"""Synthetic fixed-comparison coverage audit; not real model evolution."""
import csv
from pathlib import Path
import numpy as np
from eri_reliability.certification import certify

def main():
    rng=np.random.default_rng(92731)
    rows=[]
    for signal in (.1,.3,.6,.9):
        for angle in (.1,.5,1.2):
            for n in (32,256,2048):
                covered=reported=reported_covered=clipped=undefined=0
                widths=[]
                truth=2*np.sin(angle/2)
                a=np.array([1.,0.]); b=np.array([np.cos(angle),np.sin(angle)])
                # Calls are +/- fixed unit vectors; means signal*a and signal*b.
                # Exact known norm bound 1; SNR = signal**2/(1-signal**2).
                for _ in range(200):
                    def draw(v):
                        return np.where(rng.random((n,1))<(1+signal)/2,1.,-1.)*v
                    c=certify(draw(a),draw(a),draw(b),draw(b),norm_bound=1.,alpha=.05,max_width=.5)
                    hit=c.lower-1e-12<=truth<=c.upper+1e-12
                    covered+=hit; reported+=c.reportable; reported_covered+=hit and c.reportable
                    clipped+=c.clipped; undefined+=not np.isfinite(c.estimate)
                    widths.append(c.upper-c.lower)
                rows.append(dict(signal=signal,snr=signal**2/(1-signal**2),angle=angle,quadruples=n,trials=200,coverage=covered/200,report_rate=reported/200,reported_coverage=reported_covered/reported if reported else '',clip_rate=clipped/200,undefined_rate=undefined/200,mean_width=np.mean(widths)))
    p=Path(__file__).with_name('certificate_synthetic.csv')
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(p.read_text())
if __name__=='__main__': main()
