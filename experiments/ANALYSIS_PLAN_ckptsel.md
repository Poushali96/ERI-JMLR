# Checkpoint selection under shortcut shift: fixed plan (2026-11-26, written before running; in-project)
- **Question:** can ERI-based diagnostics improve checkpoint choice under distribution shift beyond (i) accuracy, (ii) accuracy plus a model-evidence gate, (iii) the gate plus MaxSensitivity, and (iv) the gate plus equal-compute averaging?

## Existing CIFAR study (diagnosis, cache only)
- Table 17 reproduced from `results/tables/ckptsel_summary.csv`.
- **H1 (similar norms):** median attribution norms of eligible checkpoints differ by ≤ 9%. Supported.
- **H2 (no evidence difference):** the validation ERI change differs by 0.007–0.010 between eligible checkpoints. Supported.
- **H3:** untestable without evidence ground truth.
- The 18 cases share 3 training runs.

## Controlled task
- **Features:** core c ∈ R^5, shortcut s ∈ R^5, nuisance z ∈ R^5, all N(0,1) at base.
- **Label:** y = 1[w·c + ε > 0], w = (1, 1, 1, 1, 1)/√5, ε ~ N(0, 0.5²), so core-only accuracy is about 0.91.
- **Shortcut:** s = 1.5·a·(2y − 1)·1₅/√5 + N(0, I), where a = +1 with probability p and −1 otherwise.
  - Train and validation: p = 0.95 (90% of rows have the shortcut agreeing with the label).
  - Clean test: p = 0.95.
  - Shifted test: p = 0.10 (the shortcut is reversed).
- **Groups for worst-group accuracy:** y × agreement.
- **Negative-control environment:** the same with p = 0.5 everywhere (no shortcut).
- **Split sizes:** 10 training runs (seeds 0–9); train 6000, validation 3000, clean test 5000, shifted test 5000, drawn independently per seed.
- **Model and checkpoints:** MLP 15-64-64-2, Adam lr 1e-3, batch 64, weight decay 1e-4, 60 epochs. A checkpoint is saved after every epoch (60 candidates).
- **Eligible set:** validation accuracy ≥ best − 0.005.

## Validation-only quantities, eligible checkpoints only
- **Model-only shortcut reliance:** the share of the drop in validation accuracy when s is permuted across rows, relative to the sum of the drops when s is permuted and when c is permuted.
- **Evidence gate:** share ≤ 0.5. If no eligible checkpoint passes, the gate keeps the eligible checkpoint with the lowest share.
- **Explanations:**
  - IG (deterministic, 32 steps);
  - SmoothGrad (σ = 0.3, n = 8, two independent calls; d, d_avg, d̂; "one call at 2n" uses n = 16);
  - 500 validation inputs, 8 Gaussian perturbations (σ = 0.1), admissible pairs only.
- **Reliability gate (fixed):** use d̂ only if fewer than 5% of pairs are clipped or undefined; otherwise use d_avg.

## Selectors (all choose among eligible checkpoints)
1. highest validation accuracy;
2. earliest eligible;
3. MaxSensitivity (IG, max over perturbations, relative);
4. mean relative sensitivity (IG);
5. ERI-S d (IG);
6. SmoothGrad d_avg;
7. SmoothGrad d̂;
8. SmoothGrad d̂ with the reliability gate;
9. evidence-only (gate, then highest validation accuracy);
10. evidence + ERI-S (gate, then lowest IG d);
11. evidence + d̂ with the reliability gate;
12. evidence + MaxSensitivity;
13. evidence + d_avg.

Oracle (best shifted-test accuracy): an unattainable reference only.

## Held-out outcomes
- clean and shifted test accuracy;
- worst-group accuracy (shifted);
- NLL (shifted);
- ECE (shifted, 15 bins);
- test shortcut reliance;
- test ERI-S change (IG);
- which checkpoint each selector chose.

## Primary analysis
- **Primary outcome:** shifted-test accuracy.
- **Primary contrasts (paired over the 10 training runs; mean difference, t-interval, and sign count):**
  - (a) evidence + ERI-S − evidence-only;
  - (b) evidence + ERI-S − evidence + MaxSensitivity;
  - (c) evidence + d̂(gated) − evidence + d_avg.
  - Holm over (a)–(c).
- **Secondary:**
  - evidence-only − accuracy-only (positive control for the gate);
  - every selector against accuracy-only.
- **Negative control:** in the no-shortcut environment, selectors should not differ meaningfully (|Δ shifted accuracy| < 1 point).
- **Limitations stated up front:** 10 runs, synthetic task, small power. A null on (a)–(c) is reported as a null.
