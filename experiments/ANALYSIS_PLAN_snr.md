# SNR-dependent reliability: fixed plan (2026-11-26, written before the sweep and before the ImageNet κ audit)
- **Status of the formula:** κ was derived after the Quantus data had been seen; the Quantus fit is post-hoc. The tests below are predictions: the formula and its plug-in ρ are fixed now, with no free parameters.

## Theory
- **Ratio-of-expectations identity (exact):** for independent averaged calls with Cov Σ/m,
  E⟨Ā,B̄⟩ / sqrt(E‖Ā‖² · E‖B̄‖²) = κ · cos(μ, μ′), with κ = [(1 + 1/ρ)(1 + 1/ρ′)]^(−1/2) and ρ = m‖μ‖²/tr Σ at the total budget m.
- **Plug-in convergence:** the plug-in cosine of averaged maps converges to κ·cos when the relative variances vanish (high-dimension concentration). This is a stated assumption, not proved for every noise law.

## Test 1: controlled SNR sweep (simulation)
- **Setup:**
  - Dimension D = 2000; isotropic and anisotropic (power-law spectrum) noise.
  - 4 explainers per lab: two deterministic, with population cos 0.80 and 0.60; two stochastic, with cos 0.90 and 0.70.
  - The stochastic per-call SNR ρ₁ ∈ {0.25, 0.5, 1, 2, 4, 8, 16, 64} at lab A (n). Lab B has 16 × ρ₁ (16n).
  - 150 pairs per explainer, 200 replicate labs.
- **Methods at equal compute:** one call at n; one call at 2n (≡ the average of two calls); corrected d̂ from the same two calls.
- **Predictions (fixed now):**
  - (P1) d_avg's bias equals sqrt(2 − 2κ·cos) − sqrt(2 − 2cos) within 0.01 when ρ ≥ 0.5.
  - (P2) Averaging ranks the stochastic explainers below the deterministic ones they truly beat whenever κ·cos_stoch < cos_det. With these population values, the predicted transition is at ρ₁ ≈ 1 to 2. Below the transition, τ(averaging vs truth) < 1; above it, τ = 1.
  - (P3) d̂'s τ vs truth stays near 1 until clipping or undefined values become frequent (ρ₁ < 0.5).
  - (P4) d̂ has lower MSE than averaging at every ρ₁ ≥ 0.5 for the aggregated target.
- **Reported:** bias, SD, MSE, τ vs truth, τ(A,B), clipping, undefined, per ρ₁.

## Test 2: ImageNet equal-compute audit (existing data, prediction)
- **Data:** the selfnoise sweep files (n = 4, 16, 64; same two calls for d_avg and d̂).
- **Plug-in prediction of d_avg:** from cross, den, den2 and the self-noise terms, ρ̂ = den / (½‖A₁ − A₂‖²) per input, giving predicted d_avg = sqrt(2 − 2κ̂·ĉ).
- **Comparison:** predicted vs observed d_avg per explainer, model and n. The predicted ranking flips vs the n = 64 ranking are compared with the observed ones.
- **Prediction:** a large n = 4 gap between averaging and correction where median ρ̂ < about 2 (GradientSHAP, SmoothGrad on ImageNet); a small gap where ρ̂ > 10.
