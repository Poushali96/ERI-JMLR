# Five-axis cached analysis plan (written 2026-11-26 before computing these statistics)
No new GPU work. Sources: current ERI-Bench-v2 CSVs (l2 convention) and the original Colab CSVs (l1-normalized maps, mean-|.| distance; reported with metric named, never mixed).
Uncertainty: seed-cluster bootstrap (2000) where seeds exist, else image bootstrap. Coverage = admissible fraction.
- R: per dataset x explainer x alpha: Delta_proj, Delta_unproj (vs exact-redundancy reference a=1), coverage. Gap = unproj - proj. Controls: Constant (0), Random (noise floor). Report share of cells with Delta(0.9) < Delta(0); no monotonicity claim.
- T: per dataset x explainer: Delta_T over admissible consecutive pairs, coverage, median input change, Spearman(d, input change), Delta_T in input-change terciles; stochastic explainers: SN/Delta_T using same-input self-noise from S rows.
- D: CIFAR per corruption x explainer: Delta_adm, coverage, self-noise ratio; Kendall tau of explainer ranking vs ERI-S (sigma 0.03). Original ERI-D baselines per shift.
- M: per dataset x explainer: Delta_M, coverage; validation C: Spearman(d, model output change JS) across admissible pairs; transition-level correlation of mean d with mean JS. Stochastic explainers flagged with self-noise.
Claims: descriptive unless a control/outcome exists. No result is dropped for being unfavourable.
