# ERI-R positive control: plan (written 2026-11-26 before any run)
Question: does the group projection P_R remove a within-group redistribution of credit, while keeping a change that moves credit out of the group?
Data: x ~ N(0, I_10), 2000 inputs, seeds 0-4 (seed changes the inputs). Group {0,1}. C_a: x1 <- (1-a) x1 + a x0, a in {0, 0.5, 0.9}; reference C_1 (exact copy). Two-class softmax on [0, logit].
Fixed, hand-specified models (known mechanism, no training); LSE_t = t*logsumexp(./t), t=0.1:
- W (within-group switch): logit = 2 LSE(x0, x1) + x3 - x4. Credit switches between the two copies as their order changes; group total of the gradient is exactly 2.
- C (cross-group switch): logit = 2 LSE(x1, x2) + x3 - x4. Credit moves between x1 (in group) and x2 (outside).
- L (linear control): logit = x0 + x1 + x3 - x4.
Explainers: Saliency, Grad x Input, IG (32 steps, zero baseline), Random (negative control).
Admissibility: eribench.protocol.admissible against the reference prediction; coverage reported.
Primary endpoint per model x explainer x a: Delta_proj, Delta_unproj on admissible inputs; ratio r = Delta_proj / Delta_unproj.
Pre-declared predictions (success = all hold for Saliency, GxI, IG at a = 0 and 0.5, with 95% bootstrap CI over inputs pooled across seeds):
 P1. W: r < 0.5 (projection removes most of the change).
 P2. C: r > 0.8 (projection keeps a change that leaves the group).
 P3. r(W) < r(C).
Any failure is reported as is.
