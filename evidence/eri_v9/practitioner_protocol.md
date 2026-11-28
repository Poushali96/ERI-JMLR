# M7: Practitioner protocol (v9, evidence-conditioned)
Status: proposed reporting protocol, not prospectively validated automatic selector.

## Declare the estimand before collecting maps
Use a fixed target class, feature coordinate system, explainer configuration,
transformation law and query budget. Distinguish single-call reliability
from distance between expected finite-budget maps. For multiple transforms
per input, distinguish joint-admissible weighting from per-input weighting.
Do not compare scores across axes as if they measured identical events.

## Estimator selection
- Deterministic explainer: direct normalized chord distance, with zero-map
  convention stated. Check repeatability rather than assume determinism.
- Stochastic explainer: collect independent replicates at both endpoints.
  Report averaged-map and full all-replicate corrected estimates side by side,
  including matched query costs. Full correction debiases quadratic components,
  not their nonlinear ratio. Paired correction is a comparator.
- Partial correction: lambda in [0,1] is a bias/variance tradeoff. Select on
  independent calibration tasks with known or high-budget reference maps;
  freeze before held-out evaluation. Without calibration, present a sensitivity
  profile rather than claim an optimal lambda.
- Keep undefined and clipped rates, estimated norm components, and uncertainty.
  Do not silently drop admissible undefined pairs. No universal SNR or clipping
  threshold has been validated; set task-specific criteria before evaluation.
- For fixed-pair certification, require a justified deterministic aligned
  atomic-map norm bound, independent matched quadruples, predeclared alpha and
  interval-width tolerance. Abstain if positivity or width fails. Marginal
  intervals are not simultaneous guarantees or aggregate ERI intervals.
- Report reference approximation uncertainty and differences between pooled
  and finite-budget mean-map targets. Compare actual model queries, not just
  nominal explainer sample counts.

## Axis-specific safeguards
S: bounded perturbations, deterministic and stochastic self-noise controls,
   and separate explanation quality/localization outcome.
R: compare exact-copy reference C1 with C_alpha, using a complete signed
   group-sum partition; audit joint interventions and wrong groups. Correlation
   alone does not establish functional equivalence.
T: consecutive within-subject observations, fixed time ordering, input-change
   strata, no claim that every low score is harmful. For sequential fixed-input
   reference probes use a separate detector protocol: exact-law sign betting
   requires conditional symmetry, not just equal means. Bounded-mean tests
   require predictable bounds and conditional moment assumptions. Report alarms
   before change, after change, and delay conditional on post-change detection.
D: declare corruption and severity, report eligibility by condition and all
   intervention references. Pair directional and magnitude-sensitive metrics.
   Do not choose the reference that maximizes correlation on test data.
M: fixed input and target across model versions; use function-preserving controls
   and real updates. Distinguish update detection from harmful drift detection.

## Minimum report
Model/explainer versions; split and seed IDs; transformation and alignment;
target and sampling law; estimand and weighting; candidates and admissible
counts; defined and clipped counts; mean distance and ERI; query costs;
uncertainty and its assumptions; independent quality outcome; negative results.
For repeated inputs/seeds, preserve clusters; no independent-row inference.
High ERI alone is not faithfulness: a constant explainer obtains ERI=1.
Do not combine five axes or faithfulness into a scalar without a justified
decision model. Report the profile, coverage, and uncertainty separately.

## Evidence supporting these choices
- Official LIME S: full correction wins 6/6 tested cells against averaging and
  pooling; official SHAP S has mixed results.
- M: full all-replicate correction reduces pooled RMSE by 42.4% against averaging
  in the masked-gradient pilot and 63.9% in the official LIME pilot, but gains
  vary with transition type and shrinkage.
- D: nonlinear Digits pilot 2501/8640 common eligible; worst-reference
  advantage over input distance positive in 4/6 corruption means, not uniformly
  over relative distance. Preserve the brightness failure.
- R: controlled exact-copy wrappers converge to zero after correct alignment;
  this does not validate natural correlated features.
- T: constructed streams, exact-null sign alarms 29/900; unequal-law null
  22/900 (no general guarantee); scheduled change 761/900 post-change detections,
  21/900 early alarms. Hoeffding and Bennett zero detections in this pilot.
- Bounded adaptive certificates: Gram Bernstein informative in 804/7200
  synthetic trials; no claim of generally useful interval widths.

## Open validation
Prospective estimator-selector calibration on independent models/datasets,
external temporal sequences, and independent proof review remain necessary.
This protocol does not create new thresholds, clinical guarantees or a
validated automated deployment policy.
