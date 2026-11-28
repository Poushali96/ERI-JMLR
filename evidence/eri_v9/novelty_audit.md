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

## Verified additional comparisons, 28 November 2026
Green, Hobbs, Avila, Rodriguez, Spirling and Stewart (2025), Political Analysis 33(3), 266–273, DOI 10.1017/pan.2024.22. Full publisher text inspected. Their subtraction of estimated variance from squared Euclidean distances has the same underlying quadratic correction principle as ERI; the sample covariance trace divided by n in the v9 all-replicate estimator is precisely the estimated variance of the sample mean. They also correct cosine similarity and discuss residual bias and near-zero pathologies. Do not claim a novel generic distance debiasing estimator. ERI differs in its XAI-specific conditional protocols, matched-budget evaluation, operational-vs-mean-map reporting and empirically characterized failure regimes.
Explanation Multiplicity in SHAP, arXiv:2601.12654v1, full HTML inspected: model and explanation pipeline randomness separated by seed-controlled comparisons; metric choice affects observed disagreement. Do not claim first separation of these noise sources. Compare run disagreement with expected-map change at fixed endpoints.
Jullum, Redelmeier, Aas, groupShapley, arXiv:2106.12228: constructs Shapley explanations at group level. ERI-R evaluates consistency of already-computed aligned maps; summing feature attributions is not generally identical to computing group Shapley values. No first group-attribution claim.
Feature Attribution Stability Suite, CVPRW 2026: prediction-invariance is already used as a precondition. https://openaccess.thecvf.com/content/CVPR2026W/XAI4CV/papers/Subramaniakuppusamy_Feature_Attribution_Stability_Suite_How_Stable_Are_Post-Hoc_Attributions_CVPRW_2026_paper.pdf
On the Impact of Temporal Concept Drift on Model Explanations, Findings EMNLP 2022, https://aclanthology.org/2022.findings-emnlp.298/: temporal explanation faithfulness is already studied. ERI-T's conditional consecutive-pair metric and retained-model decomposition are distinct questions; no claim of first temporal evaluation.
Search limitations: targeted keyword search, not exhaustive systematic review; some sources inspected at abstract level only. No universal originality conclusion. Full bibliography reconciliation and author review still needed.
