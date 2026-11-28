# ERI research reference core (v0.7)

This is a local, tested prototype, **not** a public release, Quantus plugin, full explainer library, or deployment certification package. It preserves the frozen ERI distance, zero-map convention, joint-admissible score, group-sum alignment, and four-call quadratic components. It also includes conditional interval and sequential evidence helpers. It does not infer correct redundancy groups, generate perturbations, align arbitrary checkpoints, or infer ground-truth reliability.

Run tests without installing anything:

```
cd software
python -m unittest discover -s tests -v
```

Minimal example:

```python
import numpy as np
from eri_reliability import admissibility, directional_distance, eri_index
p = np.array([[.8,.2],[.7,.3]])
q = np.array([[.78,.22],[.2,.8]])
g = np.array([[1.,2.],[3.,1.]])
h = np.array([[1.,2.2],[1.,3.]])
mask = admissibility(p,q).accepted
print(eri_index(directional_distance(g,h),mask))
```

Each axis supplies its own comparisons and alignment: S uses declared local perturbations; R uses the exact-redundancy reference and group-aligned maps; T uses same-subject chronological observations; D uses declared corruption/shift; M holds input fixed across checkpoints. Different alignment or target definitions are not interchangeable. The reference core does not silently substitute a pooled score for a per-input-weighted target.

The uncertainty helpers are conditional on independence and known valid bounds. The exact-law sign factor requires symmetric replicate-difference products under the null; equal mean attribution by itself is insufficient. The fixed-stage interval needs independent quadruples at one fixed comparison and one fixed explainer budget. Never replace missing/undefined distances with zero or infer a calibrated probability from an evidence process.
