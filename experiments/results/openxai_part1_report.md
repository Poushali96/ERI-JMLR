# OpenXAI HELOC-ANN, part 1 (partial reproduction; 300 test inputs; OpenXAI's own evaluator; kept out of the paper)
Mean over inputs of RIS/RRS/ROS, reported as log(mean), the convention of OpenXAI's script. Lower is more stable.

| Method | log RIS | log RRS | log ROS | Leaderboard log RIS |
|---|---|---|---|---|
| control (random) | 11.74 | 11.53 | 15.23 | — |
| Gradient | 3.66 | 3.27 | 4.96 | 4.06 |
| IG | 2.42 | 1.95 | 4.01 | 3.16 |
| Input×Gradient | 3.86 | 3.52 | 5.69 | 2.46 |
| SmoothGrad n=10, seed 0 | 12.96 | 12.83 | 15.69 | — |
| SmoothGrad n=100, seed 0 (code default) | 10.98 | 10.91 | 13.92 | −3.11 (leaderboard) |
| SmoothGrad n=1000, seed 0 | 9.69 | 9.57 | 12.74 | — |
| SmoothGrad n=100, seed=None | 11.20 | 11.12 | 14.65 | — |

SmoothGrad self-noise (‖e₁ − e₂‖/‖e₁‖, mean over inputs): n = 10: 0.97; n = 100: 0.29; n = 1000: 0.097. This falls roughly as 1/√n.

## Findings
1. **No budget reversal.** SmoothGrad is the least stable non-control method at every budget tested. Its RIS falls with n roughly in step with its self-noise: 7.2× from 10 to 100 and 3.6× from 100 to 1000, against self-noise ratios of 3.3× and 3.0×. With OpenXAI's σ = 1e-5 perturbation, SmoothGrad's stability score largely measures its self-noise.
2. **Reseeding is not the cause.** Seed 0 vs independent noise at n = 100 gives 10.98 vs 11.20.
3. **The leaderboard's SmoothGrad value (−3.11, "most stable") is not reproduced** with the public code and its configuration; it differs by about 14 log units. Deterministic methods are within 0.4–1.4 log units of the leaderboard, but Input×Gradient's position differs. The leaderboard's configuration for SmoothGrad is unknown; the paper's appendix states n = 500, which was not run (part 2 was stopped).
4. **Classification:** partial reproduction. The published SmoothGrad conclusion was not reproduced, and the cause of the discrepancy is unresolved. Not used as evidence in the paper.
