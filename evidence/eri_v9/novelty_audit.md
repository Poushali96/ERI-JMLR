# M9 initial literature audit — 2026-11-28
Search scope: explanation stability, stochastic attribution uncertainty,
model/explanation drift, representational distance debiasing, benchmark
toolkits. Initial targeted search, not systematic review.

| Work | Overlap | Defensible distinction to investigate |
|---|---|---|
| OpenXAI (NeurIPS 2022), https://arxiv.org/abs/2206.11104 | RIS/RRS/ROS, benchmarking | conditional mean-map directional estimand and matched replicate diagnostics |
| Quantus (JMLR 2023), https://www.jmlr.org/papers/volume24/22-0142/22-0142.pdf | prediction-preserving robustness, library | five declared transformation protocols with stochastic estimation, not first toolkit |
| MeTFA, https://arxiv.org/abs/2209.01782 | repeated-call uncertainty and stability | pairwise mean-map direction rather than median feature confidence |
| Slack et al. (NeurIPS 2021), https://papers.nips.cc/paper/2021/hash/4e246a381baf2ce038b3b0f82c7d6fb4-Abstract.html | Bayesian LIME/SHAP credible intervals | evaluation of arbitrary stochastic explainers rather than posterior explanation construction |
| Goldwasser and Hooker (UAI 2025), https://proceedings.mlr.press/v286/goldwasser25a.html | statistical ranking reliability | directional transformation distance versus significance of rankings |
| Diedrichsen et al., https://arxiv.org/abs/2007.02789 | unbiased noisy squared distances, crossvalidation, cosine comparison | XAI-specific conditional transformation estimand, normalized mean-map distance and failure-aware reporting; no claim new quadratic estimator |
| Statistical inference on representational geometries, https://doi.org/10.7554/eLife.82566 | noise bias and representational similarity inference | compare actual estimands and confidence methods before claiming novelty |
| Explanation Multiplicity in SHAP (2026), https://arxiv.org/abs/2601.12654 | model versus explainer randomness, metric dependence | compare protocol and target directly; no first separation claim |
| Explanation Shift Detector, https://eprints.soton.ac.uk/498652/ | attribution distribution monitoring | paired conditional directional target, rather than marginal distribution comparison |
| Explanation audits reveal silent failures (2026), https://doi.org/10.1007/s44163-026-02012-6 | drift and redundancy-aware interpretation | do not claim ERI uniquely detects model failure |
| Kasbohrer et al. (2026), https://proceedings.mlr.press/v307/kasbohrer26a.html | SHAP counterfactual fragility | compare matched shift/target conventions |

## Claim boundaries
No first claim for cosine/chord distance, monotone score, U-statistics,
noise-corrected squared distances, explanation uncertainty, drift
monitoring, group summation or comprehensive evaluation software.
Candidate contribution: ERI itself as a unified conditional five-axis
framework for directional reliability of expected finite-budget maps,
paired with matched replicate estimation, explicit nonidentifiability
and abstention diagnostics, and cross-axis empirical failure analysis.
The combined novelty is not established by this search alone.

## Next audit
Read full closest papers, especially multiplicity and representational
geometry, derive estimand comparison, verify citations and search
redundancy/group attribution and temporal consistency more deeply.
Add matched existing stability baselines only where missing and useful.
Do not claim superiority where reference-dependent or mixed.
