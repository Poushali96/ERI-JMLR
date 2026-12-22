# OpenXAI published-configuration replication (fixed 2026-11-27 before running)
- **Source:** the public OpenXAI code (MIT licence, GitHub AI4LIFE-GROUP/OpenXAI, cloned 2026-11-27). Pretrained HELOC ANN and the HELOC train/test splits from Harvard Dataverse (files 8550952, 8550942, 8550943; 1.2 MB), downloaded with the user's approval.
- **Published configuration (experiment_config.json):**
  - SmoothGrad n_samples = 100, σ = 0.1, seed = 0 (the RNG is reset on every call).
  - Stability metrics: perturbation std = 1e-5, n_samples = 1000 candidate perturbations, n_perturbations = 100 same-class, p_norm = 2, per-input seed = index.
  - n_test_samples = 1000.
- **Methods:**
  - run: control, grad, ig, itg, sg;
  - not run (packages not installed): shap, lime.
- **Primary question:** does the stability ranking of methods by mean RIS, RRS and ROS (lower is more stable) change when only SmoothGrad's sample budget changes?
  - n ∈ {10, 100 (published), 1000}, with the published seed handling.
  - Run with OpenXAI's own evaluator functions, unmodified, on the first 300 test inputs for compute; deviation: 300 instead of 1000.
- **Secondary questions:**
  - (i) The same at n = 100 with seed = None (independent noise per call), to isolate the effect of reseeding.
  - (ii) SmoothGrad self-noise: two independent n = 100 calls at the same input, giving the relative difference ‖e₁ − e₂‖/‖e₁‖. Compared with SmoothGrad's own numerator in RIS.
  - (iii) If the published HELOC-ANN numbers can be obtained, compare the n = 100 rerun with them.
- **Reporting:** method ranks per budget and per metric; the share of each SmoothGrad RIS value attributable to self-noise. No correction is claimed for OpenXAI's max-ratio metrics: the ERI correction applies to mean squared distances, not to a maximum of ratios. Any result is reported as is.

## Amendment 1 (2026-11-27, at the user's request, before any result of the main run was seen)
- **Packages:** lime, shap 0.51 and requests installed. LIME and SHAP are now run with OpenXAI's configuration:
  - SHAP = Captum KernelShap via SHAPExplainerC, n_samples = 500, seed = 0;
  - LIME: n_samples = 1000, kernel_width = 0.75, std = 0.1, seed = 0.
- **Added SmoothGrad configuration:** n = 500 (the paper's appendix setting), seed = 0.
- **Independent-noise variants** (seed = None) of SHAP, LIME and SmoothGrad n = 500.
- **Same evaluator, inputs (300), metrics and reporting as the main plan.** LIME and SHAP are regression-based: no correction is claimed for them, only whether the published ranking depends on the noise handling.

## Amendment 2 (2026-11-27, author decision on scope; before any part-2 result was seen)
- **Part 2 stopped by the author's decision on scope.** It covered LIME, SHAP, SmoothGrad n = 500 and their independent-noise variants. It was stopped before it produced any output, so no part-2 result exists or is used.
- **Part 1** (control, grad, ig, itg, SmoothGrad n = 10/100/1000 with seed 0, SmoothGrad n = 100 with seed = None, and the self-noise check) continues to completion. It is used only if verified, and is reported as a partial reproduction.
