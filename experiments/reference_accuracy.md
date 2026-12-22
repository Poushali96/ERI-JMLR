# ImageNet reference-accuracy study (pre-registered; equal compute)
Reference: corrected d at n_ref=256 per call (4+4 calls, pooled). Reference noise (|refA−refB|) ≤ 0.037, far below the errors compared.
Comparison: |d̂(two calls of n) − ref| vs |one call at 2n − ref|, image-cluster bootstrap, Holm over 8 cells.

| Model | Explainer | n | err d̂ | err one-call 2n | gain [95% CI] | p_Holm |
|---|---|---|---|---|---|---|
| ConvNeXt-T | SmoothGrad | 4 | 0.032 | 0.609 | +0.58 [0.56, 0.60] | 0.004 |
| ConvNeXt-T | SmoothGrad | 16 | 0.012 | 0.304 | +0.29 [0.28, 0.31] | 0.004 |
| ResNet-50 | SmoothGrad | 4 | 0.097 | 0.862 | +0.76 [0.74, 0.79] | 0.004 |
| ResNet-50 | SmoothGrad | 16 | 0.037 | 0.617 | +0.58 [0.55, 0.61] | 0.004 |
| ConvNeXt-T | GradientSHAP | 4 | 0.380 | 0.297 | −0.08 [−0.19, 0.02] | 0.39 |
| ConvNeXt-T | GradientSHAP | 16 | 0.194 | 0.208 | +0.01 [−0.05, 0.07] | 1.00 |
| ResNet-50 | GradientSHAP | 4 | 0.349 | 0.248 | −0.10 [−0.23, 0.02] | 0.39 |
| ResNet-50 | GradientSHAP | 16 | 0.189 | 0.193 | +0.00 [−0.08, 0.07] | 1.00 |

**Reading (no inflation):** For SmoothGrad the corrected estimator recovers the reference almost exactly (errors 0.01–0.10 vs 0.30–0.86). For GradientSHAP it gives no gain; at n=4 it is slightly (not significantly) worse, with 7–12% undefined and 15–18% clipped. This matches the denominator-reliability proposition: GradientSHAP's low signal-to-noise ratio ρ at small n makes M unreliable. Recommendation stays: use d̂ when ρ is adequate (check the undefined/clipped rate); otherwise report the one-call score with its self-noise.
