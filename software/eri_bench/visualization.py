"""Optional visualization of matched-call benchmark reports."""
import numpy as np

def plot_report(report):
    """Return matplotlib Figure; undefined scores remain missing.
    Separate panels avoid mixing score and coverage scales.
    """
    import matplotlib.pyplot as plt
    names=list(report.results)
    x=np.arange(len(names))
    values=[report.results[n] for n in names]
    fig,axes=plt.subplots(2,1,figsize=(max(7,len(names)*1.5),6),layout="constrained")
    for i,r in enumerate(values):
        if r["eri"] is None:
            axes[0].text(i,.4,"undefined",ha="center",rotation=90)
        else:
            axes[0].bar(i,r["eri"])
    axes[0].set_ylim(0,1.05)
    axes[0].set_ylabel("ERI")
    axes[0].set_xticks(x,names,rotation=20,ha="right")
    axes[1].bar(x-.17,[r["admissibility_rate"] for r in values],.34,label="Admissible / candidates")
    defined=[np.nan if r["defined_rate"] is None else r["defined_rate"] for r in values]
    axes[1].bar(x+.17,defined,.34,label="Defined / admissible")
    axes[1].set_ylim(0,1.05)
    axes[1].set_xticks(x,names,rotation=20,ha="right")
    axes[1].set_ylabel("Fraction")
    axes[1].legend()
    fig.suptitle("ERI-Bench: "+report.protocol)
    return fig
