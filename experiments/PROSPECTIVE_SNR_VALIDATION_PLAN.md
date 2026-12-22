# Prospective SNR validation: protocol (fixed 2026-11-27 before any calibration or final data exist; in-project, not an external preregistration)
- **Branch and base:** research/snr-prospective. Manuscript frozen at v17 (a7b927d, tag v17-frozen).

## Settings (not used to develop the theory)
- **S1: ViT-B/16 (torchvision IMAGENET1K_V1) on ImageNetV2.**
  - Images are disjoint from every image used before: all indices perm(1000+s)[:416], s = 0–9, are excluded. Candidates come from RandomState(31337).
  - Calibration set: 12 images. Final set: 48 images (disjoint from calibration).
  - One Gaussian perturbation per image, σ = 0.03.
  - Explainers: Saliency, IG (32 steps), SmoothGrad (σ = 0.1), GradientSHAP (16 background images, also disjoint).
- **S2: Expected Gradients (IG with baselines drawn from training data) on the HAR MLP** (seed-0 checkpoint). This is a new attribution-sampling mechanism. Comparators: Saliency, IG with zero baseline, SmoothGrad.
  - Calibration: 100 test windows. Final: 400 different test windows.
  - Perturbation: Gaussian, σ = 0.1 (standardised units).
- **Admissibility:** the usual rule applies in both settings; coverage is reported.

## Stages
1. **Development:** smoke test on 2 images or windows, discarded.
2. **Calibration (only n = 8):** two independent calls per input at n = 8, plus a reference of two calls at n = 256 (S1) or n = 512 (S2).
   - Per explainer: ρ₈ = Σ M / (½ Σ ‖A₁ − A₂‖²) (pooled ratio, per call at n = 8).
   - c = mean corrected cosine at the reference.
   - Image-bootstrap intervals.
   - D_eff estimated from the two calls' differences (U-statistic for tr Σ²).
3. **Predictions (written to `results/prospective_snr/predictions_<S>.json`** with the timestamp and commit **before any final run):**
   - For n ∈ {4, 32} (unseen budgets), assuming ρ scales linearly in n: ρ_n = ρ₈·n/8 per call, and ρ_avg = 2ρ_n for averaged calls.
   - (a) κ_n per stochastic explainer.
   - (b) Predicted mean d_avg = sqrt(2 − 2κ_n·c). Approximate: needs concentration and the Jensen step.
   - (c) Predicted ranking of all explainers by averaging (order of κ_n·c) and by correction (order of c), at n = 4 and 32. Predicted pairwise reversals between budgets.
   - (d) Regime label per explainer and n:
     - "averaging adequate" if κ_n ≥ 0.98;
     - "correction unreliable" if per-call ρ_n < 0.5 (labels from the tested regimes, not guarantees);
     - otherwise "correction improves".
   - (e) A predicted failure rate (P(M ≤ 0) bound from Prop. C.1).
   - 95% intervals from the calibration bootstrap.
4. **Final evaluation (untouched inputs):** two calls at n = 4 and at n = 32, and a reference of two calls at the high budget. Observed:
   - d_avg, d̂, and d_ref = d̂ at the reference;
   - rankings;
   - clipping and undefined rates.

## Scoring (fixed now)
- (P1) |predicted − observed mean d_avg| per explainer and n, against an a-priori tolerance of 0.05. Report all.
- (P2) Predicted vs observed ranking (Kendall τ) for averaging and for correction, at each n. Count of correctly predicted pairwise reversals.
- (P3) Regime labels vs observed errors |d_avg − d_ref| and |d̂ − d_ref| (which is smaller).
- (P4) Failure-rate bound vs observed M ≤ 0 rate.
- Image bootstrap. Reference noise is reported (the two reference calls give a self-noise estimate).
- No prediction is revised after the final data are seen. Failures are reported.

## Amendment 1 (2026-11-27, before any calibration or final data were produced)
- **Why:** the ViT-B/16 smoke test was killed (exit 137, out of memory on the 16 GB Mac) before producing any output. Per the scope decision, S1 is dropped.
- **Single independent setting:** S2, Expected Gradients on HAR.
  - Model: the HAR MLP architecture of run_tabular.py (561-128-128-6), retrained with seed 0. Checkpoints had not been saved.
  - The setting is independent of the Quantus and ImageNet experiments: different data, model and attribution mechanism. Expected Gradients was never used before.
- **Explainers:**
  - Saliency and IG with zero baseline (deterministic);
  - SmoothGrad (σ = 0.3 in standardised units);
  - Expected Gradients: baseline drawn from training rows, α ~ U(0,1), attribution = grad(b + α(x − b)) ⊙ (x − b), averaged over n samples.
- **Inputs:** calibration = 100 test windows; final = 400 other test windows, both fixed by seed 2027. One Gaussian perturbation per window (σ = 0.1). Admissibility as usual.
- **Budgets:** calibration n = 8; final n = 4 and 32; reference two calls at n = 512.
- **Predictions are pooled per explainer:**
  - Moment-normalised similarity of averaged calls = κ_n·c_mom, where c_mom = Σcross / sqrt(Σden · Σden2) at the reference, and κ_n uses ρ_avg = 2·ρ₈·n/8 (per-call ρ pooled = ΣM / ½Σ‖A₁ − A₂‖², with x′ assumed to have the same ρ).
  - **This is exact** for the pooled moment ratio up to ρ estimation error and the ρ ∝ n assumption.
  - Approximate (concentration and Jensen): mean cosine and mean distance of averaged calls.
- **Scoring:**
  - (P1) predicted vs observed pooled moment ratio of averaged calls;
  - (P1b) mean distance;
  - (P2) predicted vs observed explainer ordering by averaged mean distance and by corrected mean distance, at n = 4 and 32;
  - (P3) per-input MSE of d_avg vs d̂ against d_ref, with the reference's own self-noise reported; regime labels as in the plan;
  - (P4) observed M ≤ 0 rate vs the Prop. C.1 bound.
  - Tolerance for P1: 0.03 in similarity. Input bootstrap (2000).
- **Synthetic correctness checks:** run on known μ and Σ before calibration. The 1-D counterexample is in scripts/kappa_audit.py.
