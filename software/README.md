# ERI-Bench: private research preview

ERI-Bench evaluates conditional feature-attribution consistency along five axes, separates operational self-noise from expected-map change, and reports estimator failures. It is not a faithfulness metric or deployment certificate.

## Installation
From the repository root, using Python 3.11:
```sh
python -m pip install -e software
python -m unittest discover -s software/tests -v
```
Optional adapters: install LIME 0.2.0.1, SHAP 0.46.0, Captum 0.7.0 and CPU PyTorch 2.5.1 in a compatible NumPy 1.26.4 environment. For plotting install Matplotlib 3.9.2. See CI for the full pinned environment. The Captum adapter supports CPU eval-mode models; stochastic adapters must be used serially.

## Matched-call example
```python
import numpy as np
from eri_bench.benchmark import benchmark_pairs
from eri_bench.reporting import to_csv, to_html

class Demo:
    def explain(self, x, *, target, seed):
        return x + np.random.default_rng(seed).normal(0, .05, x.shape), 0

x = np.array([[1., 2.], [3., 1.]])
p = np.array([[.8, .2], [.7, .3]])
r = benchmark_pairs(Demo(), Demo(), x, x+.01, p, p, p.argmax(1),
                    protocol="S: synthetic perturbation", replicates=8, seed=42)
print(r.to_json())
print(to_csv(r))
with open("report.html", "w") as f:
    f.write(to_html(r))
from eri_bench.visualization import plot_report
plot_report(r).savefig("report.png")
```
This is an illustrative synthetic example, with supplied rather than model-derived probabilities. In research use actual model outputs and explicitly declared endpoint pairs, attribution targets and feature alignment. All estimators reuse the same calls. Forward-row counts exclude probability evaluation and do not measure FLOPs.

## Five axes
Use the typed wrappers in eri_bench.axes with precomputed maps shaped (pairs, replicates, features) and probability arrays shaped (pairs, classes). Temporal instead accepts ordered observations.
- S: stability(original, perturbed, p, q, epsilon=..., input_distances=..., estimator=...).
- R: redundancy(exact_reference, mixed, p, q, groups=..., alpha_mix=..., estimator=...). Declare a valid signed group-sum partition.
- D: distribution(original, shifted, p, q, shift=..., estimator=...).
- M: model_evolution(before, after, p, q, input_ids_before=..., input_ids_after=..., estimator=...). Same input IDs and aligned features.
- T: temporal(maps, probabilities, subjects=..., times=..., estimator=...). Consecutive supplied observations within subject; caller must ensure no omitted windows.

The generic benchmark runner does not enforce these axis-specific constraints. Fixed-input sequential monitoring is distinct from consecutive ERI-T.

## Interpretation
Report operational self-noise, coverage, defined rates, clipping, and uncertainty alongside scores. Undefined estimates are not zero; an aggregate is absent when an admissible estimate is undefined. Only the full-correction quadratic components are unbiased, not the nonlinear distance. Choose shrinkage independently of evaluation outcomes. Optional certificates require independent calls and externally justified aligned-map norm bounds; they are marginal fixed-pair intervals, not aggregate or simultaneous guarantees.

## Release
Private research software. Package name eri-reliability-research; no public name ownership or publication claimed. License, author list and release permission must be confirmed before public distribution. See evidence/eri_v9/REPRODUCIBILITY.md for experimental provenance.
