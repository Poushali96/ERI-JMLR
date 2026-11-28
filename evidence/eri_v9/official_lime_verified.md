# Official LIME pilot — verified run 46104027156

Source: https://github.com/Poushali96/ERI-JMLR/actions/runs/46104027156
Raw artifact: https://github.com/Poushali96/ERI-JMLR/actions/runs/46104027156/artifacts/15246579329
Implementation commit: c2ff20bf69e9bbd2c07e388394e944dfbe92d54b.
The following summary is transcribed from the successful job 140852628560 stdout (six decimal places).

| Dataset | Budget | Records | Common | Median SNR | Undefined | Clipped | Corrected RMSE | Averaged RMSE | Pooled RMSE | Queries each |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Digits | 100 | 48 | 48 | 1.197793 | 0 | .625000 | .259936 | .480467 | .391167 | 400 |
| Digits | 250 | 48 | 48 | 4.598181 | 0 | .458333 | .131252 | .293808 | .266406 | 1000 |
| Digits | 500 | 48 | 48 | 10.663205 | 0 | .354167 | .097773 | .183840 | .171057 | 2000 |
| WDBC | 100 | 48 | 48 | 3.220211 | 0 | .604167 | .161181 | .295294 | .240680 | 400 |
| WDBC | 250 | 48 | 48 | 10.193412 | 0 | .645833 | .107280 | .181631 | .176744 | 1000 |
| WDBC | 500 | 48 | 48 | 19.310436 | 0 | .500000 | .078159 | .115217 | .120013 | 2000 |

Corrected RMSE is lower in all six cells, at matched model-row query cost.
This is a descriptive pilot with 12 underlying pairs and two seeds per dataset,
not 288 independent pairs. The 20-call finite-budget reference itself is noisy.
The pooled 2n estimator may target a different expected explanation from the n-call target.
Clipping is substantial; no claim of universal superiority or unbiased directional ratios.
The earlier negative custom LIME-style results and mixed official SHAP results remain part of the evidence.
The official LIME implementation differs in neighborhood sampling, coordinates and regression details,
so this is not a controlled attribution of the difference to any one mechanism.
Raw artifact retention is finite; archive raw CSVs separately before expiration.
