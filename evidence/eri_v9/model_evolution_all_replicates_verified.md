# All-replicate ERI-M pilot: verified results
Run: https://github.com/Poushali96/ERI-JMLR/actions/runs/46105441981
Job: 140857049422; artifact: https://github.com/Poushali96/ERI-JMLR/actions/runs/46105441981/artifacts/15247477132

12,800 records; 12,568 admissible/common records per method. Pooled RMSE computed by weighting cell squared RMSE by common record count; mean bias similarly weighted. All methods defined on all admissible records.

| Method | RMSE | Mean signed bias | Cells beating averaging (20 total) |
|---|---:|---:|---:|
| Paired | .16318379 | .03976556 | 0 |
| Averaged | .08397080 | .05609574 | 0 |
| All 0 | .08397080 | .05609574 | 0 (equivalent) |
| All 25 | .07097700 | .04094104 | 20 |
| All 50 | .05950418 | .02507860 | 20 |
| All 75 | .05136960 | .01094834 | 16 |
| All 100 | .04833056 | -.00060796 | 15 |

Full correction reduces pooled RMSE 70.4% relative to paired and 42.4% relative to averaging. The paired result is retained. Full correction is unbiased only at quadratic-component level, not necessarily the directional ratio. Near-zero aggregate signed bias can mask cell-specific errors. Shrinkage comparisons are exploratory; do not select a parameter on these same results and claim confirmatory performance. Records and cells are dependent (repeated calls, overlapping splits, shared models); no independent significance claim. Controlled coordinate masking on logistic models is not official explainer validation. Confidence reportability is not assessed by this new point-estimator experiment; previous ERI-M certificates abstained throughout. Raw CSV is a time-limited Actions artifact. Independent official explainer validation and proof audit remain necessary.
