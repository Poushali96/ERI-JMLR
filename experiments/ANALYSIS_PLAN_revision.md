# Analysis plan for the pre-submission revision (written 22 December 2026, before computing any result below)

The ranking results under the same-class rule had been seen. The analyses below had not been computed.

## A. Ranking agreement under the full admissibility rule
Recreate the ImageNet inputs and perturbations of `eval_selfnoise.py` (CPU generator, same seeds) and compute, for every
image and draw, the three conditions of the paper: same class, confidence change <= 0.15, JS divergence <= 0.03 nats.
Check: the recomputed number of same-class draws must equal the stored `n_kept`.
Stored scores are means over the same-class draws of an image. They equal the full-rule scores exactly when every
same-class draw is admissible. The full-rule analysis therefore keeps those images only. Report how many remain.
Then repeat Table 2 (17 conditions, n = 4 and 16 against 64, 2,000 image bootstrap resamples) unchanged.
Report the result whatever it is.

## B. Effect of excluding undefined images
On all images with at least one same-class draw: (B1) undefined and clipped rates per explainer and budget;
(B2) every score computed on all its available images, without the common-image restriction;
(B3) the pooled corrected distance, which needs no exclusion; (B4) undefined corrected distances replaced by sqrt(2),
the value of two unrelated maps.

## C. Extended exact-reference test
Data: Digits, WDBC, Wine (scikit-learn). Models: MLPs with 32 ReLU units as in the paper, new training seeds 10-19.
Explainers: Saliency, IG, SmoothGrad with noise 0.1, 0.3, 0.5. n = 4, 16, 64. Three sets of random draws.
First 128 test inputs (or all, if fewer), first four same-class neighbours of 16, as in the paper.
Two targets, both exact: pooled relative sensitivity R and the mean directional distance d of the expected maps.
Outcomes: most stable explainer found; mean absolute error on the SmoothGrad settings; undefined and clipped rates.
Compare one call, averaging two calls, and correction. No selection of settings after seeing results.

## D. Shrinkage
Report all values of lambda (0, 0.25, 0.5, 0.75, 1) already stored in the model-update study, and check the
mean-squared-error formula for M_lambda by simulation.
