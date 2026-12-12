# Corrected-data experiment, 2026-10-06

500 STEP filenames, 4,500 settings, 78 nonconstant geometric descriptors and two controls. Restored stored volumes and documented entity counts; body surface / BBox surface is included. No fresh CAD import.

Primary evaluation: 10 outer filename-grouped folds, 3 inner folds, 50 sampled trials plus the fixed reference per outer study; 100 sampled deployment trials per target.

| Model | Target | OOF RÂ² | RMSE | MAE |
| --- | --- | ---: | ---: | ---: |
| optuna | min_quality | 0.464901 | 0.042950 | 0.031733 |
| optuna | avg_quality | 0.780176 | 0.035166 | 0.017524 |

Recommendation results:

```json
{
  "geometries": 500,
  "top_1_hit_rate": 0.29,
  "near_optimal_top_1_rate": 0.56,
  "top_3_hit_rate": 0.608,
  "near_optimal_top_3_rate": 0.842,
  "top_5_hit_rate": 0.78,
  "near_optimal_top_5_rate": 0.926,
  "mrr": 0.4750079365079365,
  "mean_min_quality_regret": 0.024560351544940417,
  "median_min_quality_regret": 0.015246875701910453
}
```

The full-data SHAP values and descriptive Top-24 overlap are interpretation aids. Pruning is exploratory; its ranks are learned inside each training fold. Learning curves repeat the fixed 600-tree reference at eight observed sample sizes; projections are conditional extrapolations.

STEP filename groups do not prove independence of forms. The historical duplicate-vector finding still limits generalization. Gain or SHAP ranking alone does not establish incremental predictive benefit or a unique measure of nesting.

Numeric checks passed. All 37 exported PDFs were rendered and visually reviewed; the two SHAP map headers and the primary metric legend were corrected. Historical data, models, thesis source and thesis PDF remain unchanged.
