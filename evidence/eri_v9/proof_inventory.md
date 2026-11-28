# M8 proof inventory and closure checks
Scope: theorem environments in main, appendix, app_framework, sec_temporal_v3/v6, sec_v7/v8 and v9 cross-axis section. Internal algebra review, not independent author sign-off.

| Label | Derivation / required conditions |
|---|---|
| prop:decomp | Independent errors cancel cross terms; ratio (n q+s+s')/(n m+s) decreases iff q s < m(s+s'). Positive m,s. |
| prop:corrected | Expand squared differences to M+Mp-2P; independence yields expectations. Not unbiased after normalization/clipping. |
| prop:kappa | Ratio of expectations exactly attenuated by kappa; not expectation of ratio. Gaussian concentration needs growing effective dimension at fixed SNR. |
| prop:denom | Var inner product = 2 mu'Cov mu + tr(Cov²); Cantelli then spectral bound. Nonzero mean and positive noise trace. |
| lem:l2norm, thm:pert, prop:red, prop:tm | Triangle inequality on normalized nonzero vectors, then conditional averaging. For zero alternative map the same stated upper bound follows separately from d=1 and raw difference equal to the reference norm. |
| prop:cov, thm:hoeff | Mixture of conditional means; bounded iid admissible units only, not correlated repeats or corrected estimator. |
| prop:calib, prop:order | Strict decreasing map preserves ordering of mean distances; monotone transformation before expectation need not preserve ordering. |
| thm:w1 | Kantorovich-Rubinstein duality on common support, fixed input weights for per-input form. |
| lem:const | Identical aligned constant maps yield zero chord, not faithfulness. |
| prop:temporal-nonid, prop:temporal-interval | Unit sphere chord covers [0,2]; angular triangle bounds attained on great circle, archive bound by convexity and Lipschitz assumption. |
| prop:temporal-eprocess | Conditional expected factor <=1; lower factor >=0 by lambda*m<=1. Require lambda predictable explicitly. |
| prop:temp-replicate-v6 | Expand independent centered D1,D2; trace product variance and mean norm of average. |
| prop:temp-alarm-v6 | Q bounded +/-4B², Hoeffding log-mgf <=8 lambda² B⁴, Ville under full conditional null. |
| prop:v7-corrected | Union Hoeffding, denominator relative error <=eta, ratio error <=2eta/(1-eta); sqrt inequality gives chord bound, away from zero divide difference of squares by d+dhat. |
| cor:v7-n | Bounded differences for independent atomic sample means; check exact allocation of four tail events in original proof before final sign-off. |
| prop:v7-ratio | Ratio perturbation bounded by (4+R²)e/(v-e); nonnegative projection cannot enlarge squared-target error. |
| prop:v7-admit | TV of conditional laws =1-p_intersection/max(pA,pB); bounded integrand range 2. |
| prop:v7-dref | Integrate gradient along removed-signal segment; translation equivariant reference fixes segment displacement, gradient Lipschitz. |
| prop:v7-rgram | Quadratic form relative errors <=eta; bilinear perturbation <=eta sqrt(ab); same ratio and chord bounds as corrected components. |
| prop:v7-bennett | Conditional Bennett mgf; trace covariance bound and q<=tau; centered upper 4B² follows q>=0 for independent replicate statistic. |
| prop:v7-sign | Identical endpoint laws give symmetric differences; sign expectation zero. |
| prop:v8-ref-cert | Hoeffding each paired loss range 2C, union over K, convex weighting; no claim for correlations. |
| v9 all-replicate | Sample covariance identity, LLN; see mathematical_audit.md. |
| v9 adaptive intervals | Joint scalar box, conservative ratio and Gram gap bounds; see mathematical_audit.md. |

Open items: inspect full proof of effective-dimension rate and within-call bounded-difference corollary; verify all source constants and citations; independently check all author claims. This inventory is not a complete proof audit. No frozen numeric evidence modified.

## Follow-up checks
- Within-call corollary: E||A-a|| <= B/sqrt(n), bounded difference 2B/n per draw, tail exp(-ns²/(2B²)); union over four calls yields the stated log(4/alpha). Inner products differ by at most 2B times norm error. Verified.
- Effective dimension: Gaussian norm variance formula and spectral norm <= sqrt(tr Sigma²) give the displayed relative variance. Independence bounds E|1-sqrt(Q/q)sqrt(T/t)| by sum of marginal relative absolute errors, via E sqrt(Q/q)<=1 and |sqrt(u)-1|<=|u-1|. For the cross term, Cauchy-Schwarz gives tr(Sigma Sigma') <= sqrt(tr Sigma² tr Sigma'²); linear terms vanish relative to qt at fixed positive SNR as effective dimensions grow. Verified under assumptions.
- Temporal e-process: predictable bet explicitly added to theorem statement, rather than assuming adapted bets suffice.
- This closes the two identified algebra checks. It is an internal derivation audit, not an independent expert verification of every empirical or bibliographic claim.
