# Independent benchmark replication: fixed protocol (written 2026-11-26 before any outcome was computed)
Not a formal preregistration (not time-stamped externally); fixed in-project before running.

## Benchmark selection
- Candidates considered (feasibility only, no outcomes):
  - **OpenXAI:** not installable from PyPI; needs external pretrained-model downloads.
  - **Quantus ImageNet ResNet-18:** max-sensitivity needs about 10^6 backward passes per budget, too costly on an M1.
  - **Quantus MNIST/LeNet:** chosen.
- **Chosen pipeline:**
  - Quantus 0.6.0 `MaxSensitivity` robustness evaluation, with the Quantus `LeNet` (quantus.helpers.model.models) on MNIST, the setting of the Quantus getting-started tutorial.
  - It is independent of our pipeline: a different dataset, model family, perturbation family and metric implementation.
- **Criteria met:**
  - public code and documented metric;
  - stochastic explainers with a budget parameter (Captum GradientShap n_samples, default 5; Captum NoiseTunnel SmoothGrad nt_samples, default 5);
  - deterministic comparators;
  - runs on available hardware.
- **Scope of the claim:** benchmark-inspired. We do not claim to reproduce any published ranking.

## Fixed configuration
- **Models:** 5 LeNet models, seeds 0–4. Each is trained 3 epochs (Adam, lr 1e-3, batch 128) on MNIST train, pixels in [0,1], no normalization. Test accuracy is reported.
- **Images:** 200 test images per seed, drawn with numpy seed 2027 + seed. The target is the predicted class.
- **Explainers:**
  - deterministic: Saliency (|grad| as in quantus.explain), IntegratedGradients (zero baseline, 50 steps), InputXGradient;
  - stochastic: GradientShap (baselines = zeros plus a uniform random image, stdevs 0.0 as in Captum's default) and SmoothGrad (Captum NoiseTunnel smoothgrad, stdevs 0.15).
  - Deviation: quantus.explain has no torch SmoothGrad, so Captum NoiseTunnel is called directly.
- **Benchmark metric:**
  - Quantus MaxSensitivity: perturbation x' = x + U(−0.2, 0.2) (Quantus uniform_noise, lower_bound 0.2), no prediction filter;
  - score = max over 10 perturbations of ‖a(x') − a(x)‖_F / ‖a(x)‖_F;
  - nr_samples = 10, a deviation from the default of 200, for compute.
  - Validated against `quantus.MaxSensitivity` on deterministic explainers before use.
- **Budgets:**
  - A: n = 5, the toolkit default;
  - B: n = 64;
  - reference: n = 512, independently seeded, two calls.
- **Scores per explainer** (lower is more stable; explainer score = mean over images):
  1. benchmark MaxSensitivity (one call per input);
  2. mean normalized relative sensitivity (one call);
  3. one-call directional distance d;
  4. one call at 2n, directional;
  5. two-call averaged directional d_avg;
  6. corrected d̂, from the same two calls of n;
  7. corrected R̂ (relative).
  - Scores 3–7 use admissible perturbations only (same class, |Δp| ≤ 0.15, JS ≤ 0.03), the mean over the same 10 perturbations; coverage is reported.
  - Deterministic explainers have identical calls, so for them d = d_avg = d̂.
- **Targets:**
  - the benchmark score targets MaxSensitivity of the mean map, with reference = MaxSens at n = 512;
  - d, d_avg, 2n and d̂ target the mean-map direction change, with reference = d̂ at n = 512.

## Outcomes
- **Primary:**
  - (A) top explainer at n=5 vs n=64, per seed, for each score;
  - (B) Kendall τ between the 5-explainer rankings at n=5 and at n=64, per seed, averaged; with 3 deterministic explainers, the 3 deterministic pairs are fixed, so we also report concordance among the 7 non-fixed pairs;
  - (C) Kendall τ of each n=5 ranking with its own reference ranking;
  - (D) equal compute: |score − ref| for d̂ (2 calls of n=5) vs one call at n=10 vs d_avg, per stochastic explainer.
- **Inference:**
  - image bootstrap within seed (2000), paired across scores and budgets, averaged over the 5 seeds; seeds are fixed, so intervals do not cover architecture variation;
  - Holm adjustment over the primary contrasts: τ(d̂) − τ(benchmark) and τ(d̂) − τ(d_avg) for (B); error(d̂) − error(1-call 2n) and error(d̂) − error(d_avg) for each stochastic explainer for (D).
- **Missing data:** undefined d̂ (M ≤ 0) is reported. Rankings use images valid for all explainers in both labs.
- **Success:**
  - corrected ranking τ (B) exceeds the benchmark τ, with Holm-adjusted p < 0.05;
  - d̂ error is below equal-compute error for at least one stochastic explainer, with no significant loss for the other.
  - Null or negative results are reported as is; no other benchmark will be tried.

## Amendment (same day, before any outcome was computed)
- **Primary benchmark score:** Quantus MaxSensitivity with its default `normalise=True` (normalise_by_max: divide each map by its max |value|), column `maxsens_q`.
- **Secondary score:** the same score without normalisation, column `maxsens`.

## v16 corrected rerun (declared 2026-11-26 before running; v15 data kept unchanged in results/quantus_bench/)
- **Validity problem found in the audit.**
  - GradientShap's random baseline image was drawn from a seed shared by the n=5 and n=64 labs.
  - Their residuals against a reference were correlated 0.81, against 0.44 with independent seeds, so the two labs were not independent for GradientShap.
  - The random baseline was also not Quantus's configuration: `quantus.explain` uses a zero baseline.
  - SmoothGrad was unaffected (0.031 vs 0.036).
- **Rerun:**
  - GradientShap uses a zero baseline, Captum `n_samples`, stdevs 0.
  - Every lab and call (A, B, reference, 2n) gets a disjoint seed.
  - Everything else is unchanged.
  - The rerun also saves per-call attribution norms and the cross and den2 terms.
- **Native benchmark score:** the installed Quantus 0.6.0 source sets `normalise=False` by default; the docstring says True, but the code says False. The native score is therefore the unnormalised MaxSensitivity (`maxsens`). The max-normalised variant is reported as a configured variant.
- **Same analyses as above plus pre-declared sensitivity handlings:**
  - canonical;
  - common-valid pairs (no clipped or undefined value for any stochastic explainer in either lab);
  - failure-aware per explainer;
  - aggregate-before-nonlinearity R̂.
- **Norm thresholds for the near-zero diagnostic**, fixed now: 1e-12 (canonical), 1e-8, 1e-6, and 1e-3 × the median norm.
