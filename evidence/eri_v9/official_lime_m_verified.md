# Official LIME ERI-M replication (verified)
Run https://github.com/Poushali96/ERI-JMLR/actions/runs/46105671010
Artifact https://github.com/Poushali96/ERI-JMLR/actions/runs/46105671010/artifacts/15247168052
384 common records per method, eight cells of 48. Pooled RMSE from equally weighted squared cell RMSEs printed to six decimals.
| Method | RMSE | Cells beating averaging |
|---|---:|---:|
| Paired | .139002 | 5 |
| Averaged | .250248 | 0 |
| All 50 | .185850 | 8 |
| All 100 | .090304 | 5 |
| Pooled | .193077 | 8 |
All methods defined throughout. Full correction pooled RMSE reduction 63.9% versus averaging, 53.2% versus pooled. Gains dominated by unchanged-model cases. Pooled wins every retrained cell; full correction wins every unchanged cell versus pooled. Finite-budget reference for retrained models uses 64 independent draws per endpoint, not exact population truth. Pooled estimator may target another budget-dependent expectation. Familiar datasets, new model seeds; repeated records not independent. No universal superiority or significance claim. Raw artifact retention finite. Confidence certificate performance not assessed here.
