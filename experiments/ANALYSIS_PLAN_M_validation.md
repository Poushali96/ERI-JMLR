# ERI-M controlled validation plan (fixed 2026-11-26 before running)
- **Hypothesis:** ERI-M is larger for a checkpoint whose evidence shifted from feature group A to group B than for a function-preserving parameter change, with the predicted class unchanged.
- **Data:** synthetic tabular data, x ∈ R^12.
  - Group A = features 0–3, group B = 4–7, nuisance = 8–11, all N(0,1).
  - Label y = 1[s_A + s_B > 0], with s_A = sum of group A and s_B = sum of group B; both groups are predictive.
- **Models:** MLP 12-64-64-2, ReLU, 5 seeds.
  - **Checkpoint A:** trained 30 epochs on data where group B is replaced by noise in 90% of rows, so it relies on A.
  - **Checkpoint B:** A with its hidden neurons permuted in both layers (and the adjacent weights). The function is identical, checked numerically (max |Δlogit| < 1e-5).
  - **Checkpoint C:** A fine-tuned 30 epochs on data where group A is replaced by noise in 90% of rows, so it shifts to B.
- **Evaluation:** 2000 fresh inputs per seed. Primary population = inputs where A and C predict the same class (prediction-compatible). The admissible subset (|Δp| ≤ 0.15, JS ≤ 0.03) is secondary; its coverage is reported.
- **Independent outcome:**
  - Group reliance r_G(x) = drop in the target logit when group G is set to its mean 0.
  - Evidence share s(x) = r_A / (|r_A| + |r_B|).
  - Evidence change = |s_A − s_C|. This is model-only.
- **Explainers:** Saliency, IG (32 steps), Grad×Input, SmoothGrad (n=16, σ=0.3, two calls), Random, Constant.
- **Comparisons:**
  - d(A, A) (self-noise; SmoothGrad and Random only);
  - d(A, B) (function-preserving);
  - d(A, C) (evidence shift);
  - for SmoothGrad: one-call d, d_avg and d̂ at equal compute.
- **Primary outcomes:**
  1. Paired mean difference d(A,C) − d(A,B) per explainer. Seed-level mean ± SD, and an input bootstrap within seed.
  2. Spearman ρ between per-input d(A,C) and the evidence change.
- **Success:**
  - (1) d(A,C) − d(A,B) > 0 with the CI excluding 0 for all three deterministic explainers in all 5 seeds;
  - (2) ρ > 0 with the CI excluding 0 for at least 2 of 3 deterministic explainers.
  - Holm over 6 primary tests (3 explainers × 2 outcomes).
- **Note:** gradient explainers are exactly invariant to the hidden permutation, so d(A,B) ≈ 0 is expected. A nonzero value would be an invariance failure, reported as such.
