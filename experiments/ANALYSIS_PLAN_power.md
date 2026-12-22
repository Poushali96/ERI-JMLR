# Analysis plan: real-ImageNet replication and low-sample stochastic explainers
Written 2026-11-25T00:25:52Z, before any result of seed 2 or of the n=4 runs was opened (only the log's
progress lines were read). Seed-1 n=16 results HAD been seen; the hypothesis below was
motivated by them, so it is **not preregistered**, and seed 1 is not confirmatory.

## Data
- Seed 1, n=16 (existing, seen): results/evidence_imagenet/{model}/seed1. No two-call-average columns.
- Seed 2, n=16 (replication): results/evidence_imagenet/{model}/seed2.
- n=4, SmoothGrad and GradientSHAP, seeds 1 and 2: results/evidence_imagenet_n4. Same images, pairs and outcomes as the n=16 run of the same seed (pairs are built from the model only).
- Equal-compute backfill: results/evidence_imagenet_eqc (seed 1 all explainers, ResNet-50 seed 2),
  identical code with added columns d_avg, rel_avg, num, den, den2, cross. Original files are not modified;
  the overlapping columns (d, d_corr, rel, raw) are checked for agreement with the originals.
- Models ResNet-50, Swin-T, ConvNeXt-T; 150 images per model per seed (300 per model over two seeds);
  4 pair types (top/low cell, removed/half-faded), sigma 0.02. DeepLIFT is not in this design (not added).

## Hypothesis (motivated by seed 1)
Directional distance with noise correction tracks model-only evidence change better than relative
sensitivity for stochastic explainers; for deterministic explainers the two are expected to tie.

## Outcome and unit
- Primary outcome: Spearman rho of the score with TV (model-only occlusion-evidence change), admissible pairs.
- Unit of independence: the image (4 pairs per image). All CIs: 2000-resample paired image-cluster bootstrap.

## Equal compute
Every input gets two calls of n samples. Primary contrast at equal compute:
**ERI-corr (d_hat, 2 calls) minus relative, two-call averaged (rel_avg, 2 calls).**
Secondary equal-compute contrast: d_hat minus d_avg (two-call averaged direction).
One-call toolkit scores (rel, raw, d) are practical reference baselines, labelled as one-call (half the compute).
n=4 vs n=16 is a budget comparison, never called equal compute.

## Primary family (Holm, alpha = 0.05, two-sided)
12 tests: {SmoothGrad, GradientSHAP} x {ResNet-50, Swin-T, ConvNeXt-T} x {seed-2 n=16; n=4 pooled over seeds 1-2}.
- Common-valid-pair analysis: all scores evaluated on the pairs where every score is defined.
- **Supported**: at least one Holm-significant positive cell AND the model-averaged pooled stochastic contrast
  (bootstrap over images within each model, average of per-model deltas) has CI > 0 AND no Holm-significant negative cell.
- **Contradicted**: pooled contrast CI < 0 or any Holm-significant negative cell.
- **Inconclusive**: otherwise.

## Secondary (reported, no significance claims beyond unadjusted CIs)
- Deterministic explainers, seed 2: ERI d vs rel and rel_avg (expected tie).
- Seed 1 vs seed 2 side by side (replication of the 3/15 pattern), then pooled over seeds.
- n=4 vs n=16 on the same pairs; d_hat vs d_avg at each n.
- AUROC with event = TV above the per-model median of admissible pairs (fixed rule, score-independent).
- Coverage-aware: candidate, admissible, defined, clipped, num<0, den<=0, final coverage per method.
- Retained vs excluded pairs: TV, event rate, input change, self-noise sn_d, model, explainer.
- Low-SNR: performance vs binned sn_d; bias of n=4 estimators against the n=16 two-call average on the same pair
  (approximate high-sample reference).

## Planted-model held-out audit (existing data, no new run)
Budgets 20% and 50%, thresholds from validation images only, applied unchanged to test images.

## Not done
No new estimator, no adaptive or outcome-tuned abstention, no change to outcome or grid.
