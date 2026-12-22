# Explanation Reliability Index (ERI)

Code, analysis plans, and saved results for the paper

> **Explanation Reliability Index: A Five-Axis Framework for Evaluating Feature Attributions, Self-Noise, and Noise-Corrected Stability**
> Poushali Sengupta, Sabita Maharjan, Frank Eliassen, Shashi Raj Pandey, and Yan Zhang.
> Manuscript prepared for the *Journal of Machine Learning Research* (JMLR), December 2026.

[Paper](source/main.pdf) · [Online Appendix](source/supplement.pdf) · [License: MIT](LICENSE)

## What ERI does
Many explainers use random sampling and return different attributions for the same input. We call this variation *self-noise*. It distorts stability benchmarks: an explainer can look more stable only because it used more samples. ERI

1. measures how much an explanation changes along five axes: input noise (**S**), feature redundancy (**R**), time (**T**), distribution shift (**D**), and model updates (**M**);
2. reports the self-noise by calling the explainer twice on the same input;
3. estimates the change of the *expected* explanation from these calls, and abstains when too many estimates are undefined or clipped.

ERI measures consistency, not correctness. ERI-S is the validated core. The other axes are explored in controlled settings, and the pre-declared criterion for ERI-D failed.

## Installation
Python 3.10 or newer. The package needs only NumPy.
```bash
git clone https://github.com/Poushali96/ERI-JMLR.git
cd ERI-JMLR
python -m pip install -e software
python -m unittest discover -s software/tests -v
python software/tutorials/five_axes.py
```

## Minimal example
```python
import numpy as np
from eri_bench.benchmark import benchmark_pairs

class NoisyExplainer:
    def explain(self, x, *, target, seed):
        return x + np.random.default_rng(seed).normal(0, .05, x.shape), 0

x = np.array([[1., 2.], [3., 1.]])          # two inputs
p = np.array([[.8, .2], [.7, .3]])          # predicted probabilities
report = benchmark_pairs(NoisyExplainer(), NoisyExplainer(), x, x + .01, p, p,
                         p.argmax(1), protocol="S: synthetic", replicates=8, seed=42)
print(report.to_json())
```
See `software/README.md` for all five axes.

## Repository layout
| Folder | Contents |
|---|---|
| `software/` | Python package, unit tests, tutorials |
| `experiments/code/` | CIFAR-10, ImageNet, Quantus, and tabular experiments; its README lists every command |
| `experiments/results/` | Saved per-pair results and generated tables |
| `experiments/digits/` | Exact-reference test with saved results |
| `experiments/*.md` | Analysis plans |
| `evidence/` | Further studies, mainly for the Online Appendix |
| `source/` | LaTeX source and PDFs of the paper and the Online Appendix |
| `docs/` | Data sources, reproduction notes, and `extended_notes.pdf` (earlier, longer appendix with studies of monitoring over time that are not part of the submission) |

## From the paper to the code
| Result | Script |
|---|---|
| Distance, admissibility rule | `experiments/code/eribench/protocol.py` |
| Corrected estimators (Proposition 2) | `experiments/code/eribench/noisecorr.py` |
| Figure 1 | `experiments/code/scripts/make_intro_figure.py` |
| Figure 2, Table 7 (budget sweep) | `experiments/code/scripts/eval_selfnoise.py` |
| Figure 3, Tables 8 and 9 | `experiments/code/scripts/eval_imagenet.py`, `experiments/code/runner_upgrade_v3/eval_imagenet_matched.py` |
| Table 3, Figure 4 (ranking agreement, same class) | `experiments/code/scripts/analyze_twolab.py` |
| Table 3 (full admissibility rule), checks of excluded images | `experiments/code/scripts/admissibility_twolab.py`, `experiments/code/scripts/analyze_twolab_fullrule.py` |
| Independent ImageNet reference | `experiments/code/scripts/eval_imagenet_reference.py` |
| Quantus benchmark | `experiments/code/scripts/eval_quantus_bench_v2.py` |
| Table 4 (exact reference) | `experiments/digits/run_mlp.py`, `experiments/digits/run_cnn.py` |
| Table 5 (extended exact reference) | `experiments/digits/run_extended.py` |
| Proposition 3 (shrinkage) | `experiments/digits/check_shrinkage.py` |
| Table 6 (controlled tests) | `experiments/code/scripts/eval_{R,T,D,M}_validation.py` |
| ERI-R with identical functions | `evidence/eri_v9/r_functional.py` |
| ERI-M with repeated calls | `evidence/eri_v9/model_evolution_all_replicates.py`, `evidence/eri_v9/official_lime_m.py` |

## Quick checks
```bash
python -m pip install numpy scipy pandas scikit-learn
python experiments/digits/run_mlp.py out_mlp             # Table 4, MLP rows: seconds on a CPU
python experiments/code/scripts/analyze_twolab.py        # Table 3, same-class rule: about one minute
python experiments/digits/run_extended.py out_extended   # Table 5: seconds on a CPU
cd experiments && python code/scripts/analyze_twolab_fullrule.py results/selfnoise results/admissibility/imagenet_draws.csv out.json && cd ..   # Table 3, full rule
bash scripts/build_paper.sh                              # both PDFs; needs a TeX distribution with cm-super
```
`run_cnn.py` also needs PyTorch (versions in `experiments/digits/environment.txt`). Recomputing the CIFAR-10 and ImageNet maps needs a GPU and the data sets. Random explainers then reproduce in distribution, not bit for bit.

## Data and limits of this release
Raw data sets and trained CIFAR-10 checkpoints are not included; see [`docs/data_provenance.md`](docs/data_provenance.md). For the OpenXAI diagnostic in the Online Appendix, only the plan, the summary values, and the report are available.

## Citation
```bibtex
@unpublished{sengupta2026eri,
  title  = {Explanation Reliability Index: A Five-Axis Framework for Evaluating
            Feature Attributions, Self-Noise, and Noise-Corrected Stability},
  author = {Sengupta, Poushali and Maharjan, Sabita and Eliassen, Frank and
            Pandey, Shashi Raj and Zhang, Yan},
  year   = {2026},
  note   = {Manuscript}
}
```
An earlier preprint introduced the ERI name and score: [arXiv:2602.05082](https://arxiv.org/abs/2602.05082).

## License and contact
The code is released under the MIT license. Style files and third-party data keep their own terms. Contact: Poushali Sengupta, poushals@ifi.uio.no.
