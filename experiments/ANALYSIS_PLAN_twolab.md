# Analysis plan: two-laboratory ranking reproducibility (written 2026-11-26T02:42:16Z, before any two-lab statistic was computed)

Data: existing ImageNet self-noise sweep (results/selfnoise). 4 models (ResNet-50, DenseNet-121, ConvNeXt-T,
Swin-T) x 5 seeds x 50 images (sigma=0.03). Explainers: Saliency, IG (deterministic, one run), SmoothGrad,
GradientSHAP at n in {4,16,64}, independent draws per budget, same images and perturbations within a seed.
Grad x Input and ViT are not in this sweep and are not added. Per-budget curves were already shown (Fig. sweep);
the *ranking-agreement* statistics below have not been computed before. Exploratory in the sense that the sweep
was seen; the comparisons and success rule are fixed here.

Labs: Lab A = n 4, Lab B = n 64 (primary); n 16 vs 64 secondary. Same images, metric and admissibility.
Scores ranked (lower = more stable), mean over the condition's common valid images:
  rel (toolkit relative, one call), d (one-call ERI distance), avg_rel and d_avg (two calls averaged, equal compute
  to the corrected scores), d_corr (corrected ERI distance), Rhat = sqrt(sum num / sum den) (corrected relative).
Raw (unnormalised) sensitivity is not stored in this sweep and is omitted.
Unit: model x seed condition (20). Outcomes: Kendall tau between Lab A and Lab B rankings of the 4 explainers;
top-explainer agreement; number of pairwise reversals (of 6). Coverage: images with d_corr defined.
Uncertainty: image bootstrap (1000) within each condition, same images resampled for both labs and all scores.
Primary family (Holm, alpha 0.05): mean tau difference over 20 conditions for
  (1) d_corr - rel, (2) d_corr - avg_rel (equal compute), (3) Rhat - rel.
Success: (2) significant and positive. If only (1)/(3) are positive, the benefit is attributed to extra calls,
not correction, and is reported as such. Inclusion: only if it adds beyond the existing sweep figure.
