# M8 first-pass mathematical audit (not independent peer review)

Scope: frozen core geometry and framework definitions; v9 all-replicate,
adaptive fixed-pair certificate, and constructed temporal pilot. No changes
to frozen source or results. Full manuscript proof-by-proof review remains open.

## A. All-replicate components: algebra verified
Let A_i iid with mean a and covariance Sigma_A, B_j iid with mean b and
covariance Sigma_B, independent across endpoints. With n and m calls:
E||Abar||^2=||a||^2+tr(Sigma_A)/n, E tr(S_A)=tr(Sigma_A).
Thus M_lambda=||Abar||^2-lambda tr(S_A)/n has expectation
||a||^2+(1-lambda)tr(Sigma_A)/n, and analogously M'_lambda.
P=Abar dot Bbar is unbiased for a dot b. At lambda=1,
M is the average of ordered off-diagonal inner products, hence unbiased;
N=M+M'-2P unbiased for ||a-b||^2. This does not imply unbiasedness
of cosine, clipped distance, conditional-on-defined estimator, or ERI.
Consistency for fixed nonzero means under finite second moments follows
from LLN and continuous mapping, including clipping. No general MSE
dominance over averaged maps or pooled explainer calls follows.

## B. Adaptive certificate: interval construction verified conditionally
Independent iid quadruples, known deterministic atomic norm bound B,
nonzero population endpoint norms, fixed sample size. M,M',P scalar
observations each in [-B^2,B^2]. N=M+M'-2P lies in [-4B^2,4B^2]
by triangle inequality. IMPORTANT: the code comment that N equals
(A1-B1) dot (A2-B2) is false for the implemented symmetric cross-term:
that expression uses only two of the four cross-products. The stated
range and expectation remain valid. Correct the comment, not the statistic.
For k=3 or 4 intervals, two-tail Hoeffding or empirical Bernstein at
delta=alpha/k and union bound give joint coverage >=1-alpha under
their respective assumptions. Restrict squared norms to [0,B^2],
P to [-B^2,B^2], N to [0,4B^2]. If lower norm limits are positive,
denominator range [sqrt(ml*ql),sqrt(mh*qh)] is valid; ratio extrema
on rectangular box occur at corners. Clip feasible cosine to [-1,1]
then reverse endpoints under sqrt(2-2c). Gram identity:
N=(sqrt(M)-sqrt(M'))^2+sqrt(M*M')*d^2 for population components.
Distance between the two norm intervals provides lower gap; maximum
endpoint difference provides upper gap. Combining conservative bounds
and intersecting with cosine interval preserves coverage on the same
joint event. Returning [0,2] when positivity/feasibility fails is
conservative for nonzero population norms. This is an identity-based
outer interval, not an exact PSD optimization.
No conditional-on-reportability coverage, simultaneous pairwise
coverage, aggregate ERI coverage or optional-stopping coverage implied.
Empirical Bernstein theorem reference and constants require independent
source verification before publication.

## C. Temporal pilot: conditional proof checks
For each fixed predictable input and independent fresh endpoint draws,
D1,D2 independent with common difference mean delta, so E Q=||delta||^2
for Q=D1 dot D2. Under equal means, E Q=0. If atomic calls norm <=B,
each D norm <=2B, normalized q=Q/(4B^2) in [-1,1].
Cov(D) trace <=2B^2/n under independent calls, so E Q^2 =
tr(Cov(D)^2) <=4B^4/n^2 under equal means, implying E q^2<=1/(4n^2).
Hoeffding log factor lambda q-lambda^2/2 and Bennett factor
lambda q-v(expm1(lambda)-lambda) are valid conditional supermartingale
increments under corresponding assumptions. Fixed convex mixtures
retain validity; Ville crossing at 1/alpha controls ever-alarm under
the full path null. Exact endpoint call-law equality implies symmetric
D1 and hence Q, even with atoms at zero; sign factor 1+gamma sign(Q)
has conditional mean 1. Equal means alone do not imply symmetry.
Predictable B must not depend on current stochastic draws; in this pilot
B computed from both known deterministic map targets before draws.
No reset/restart or simultaneous detector-selection guarantee.
This pilot tests fixed-input reference comparisons on a constructed
stream, not the consecutive-observation ERI-T score itself; present as
a monitoring extension and retain separate natural-window evidence.

## D. Frozen geometry and estimands: preliminary checks
Normalized chord range [0,2] with zero convention; monotone map
1/(1+Delta); partial identification p Delta <= Delta_all <=
p Delta+2(1-p) for p>0; conditional joint versus per-input weighting
must remain distinct. Constant aligned explanation can yield ERI=1,
so reliability is not faithfulness. Zero convention is exact in the
math; implementation uses norm tolerance 1e-12. Near-threshold behavior
must be documented. General framework proofs not exhaustively reviewed.

## Open blockers
Audit every manuscript theorem against actual estimand, sampling unit,
constants and code; independent derivation of alignment perturbation
bound and existing self-noise theory; check bibliography/theorem sources;
numerical overflow and boundary cases; reproduce results from pinned
environment and archive artifacts. No claim of complete proof audit.
