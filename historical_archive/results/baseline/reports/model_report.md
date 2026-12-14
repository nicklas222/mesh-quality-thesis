# LightGBM Mesher Recommender Report

## Dataset
|   rows_total |   rows_quality_training |   geometries_total |   geometries_quality_training |   unique_parameter_combinations |   failed_mesh_runs |   ok_mesh_runs |
|-------------:|------------------------:|-------------------:|------------------------------:|--------------------------------:|-------------------:|---------------:|
|         5294 |                    4501 |                590 |                           501 |                               9 |                792 |           4501 |

## Atypical Geometry Audit
Flagged files/geometries: 244
| file       |   suspicion_score | suspicion_flags                                                                                                                                                                               |   ok_rows |   failed_rows |   failure_rate |   min_quality_max |   avg_quality_max |
|:-----------|------------------:|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------:|--------------:|---------------:|------------------:|------------------:|
| B6345.step |                15 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_max_top5pct; face_aspect_p95_top5pct; small_feature_ratio_bottom5pct; small_feature_ratio_le_0.001                        |         0 |             9 |              1 |       nan         |        nan        |
| B6497.step |                15 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_max_top5pct; face_aspect_p95_top5pct; small_feature_ratio_bottom5pct; small_feature_ratio_le_0.001                        |         0 |             9 |              1 |       nan         |        nan        |
| B5824.step |                13 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_max_top5pct; face_aspect_p95_top5pct                                                                                      |         0 |             9 |              1 |       nan         |        nan        |
| B5882.step |                13 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_p95_top5pct; small_feature_ratio_bottom5pct; small_feature_ratio_le_0.001                                                 |         0 |             9 |              1 |       nan         |        nan        |
| B6537.step |                13 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_max_top5pct; face_aspect_max_gt_1e6                                                                                       |         0 |             9 |              1 |       nan         |        nan        |
| B5889.step |                12 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_p95_top5pct; small_feature_ratio_bottom5pct                                                                               |         0 |             9 |              1 |       nan         |        nan        |
| B6027.step |                12 | best_min_quality_bottom10pct; best_avg_quality_bottom10pct; runtime_max_top5pct; num_nodes_max_top5pct; face_aspect_p95_top5pct; small_feature_ratio_bottom5pct; small_feature_ratio_le_0.001 |         9 |             0 |              0 |         0.0493884 |          0.308215 |
| B5954.step |                11 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; curved_entity_ratio_top5pct                                                                                                           |         0 |             9 |              1 |       nan         |        nan        |
| B5989.step |                11 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; curved_entity_ratio_top5pct                                                                                                           |         0 |             9 |              1 |       nan         |        nan        |
| B6142.step |                11 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; curved_entity_ratio_top5pct                                                                                                           |         0 |             9 |              1 |       nan         |        nan        |
| B6180.step |                11 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; face_aspect_max_top5pct                                                                                                               |         0 |             9 |              1 |       nan         |        nan        |
| B6420.step |                11 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; small_feature_ratio_bottom5pct; small_feature_ratio_le_0.001                                                                          |         0 |             9 |              1 |       nan         |        nan        |
| B6017.step |                11 | best_min_quality_bottom10pct; runtime_max_top5pct; num_nodes_max_top5pct; face_aspect_max_top5pct; face_aspect_p95_top5pct; small_feature_ratio_bottom5pct                                    |         9 |             0 |              0 |         0.0950707 |          0.600528 |
| B6023.step |                10 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; small_feature_ratio_bottom5pct                                                                                                        |         0 |             9 |              1 |       nan         |        nan        |
| B6268.step |                10 | high_failure_rate=1.00; low_ok_rows=0; no_quality_rows; small_feature_ratio_bottom5pct                                                                                                        |         0 |             9 |              1 |       nan         |        nan        |
Full CSV: `data_quality/atypical_geometry_audit.csv`

## Targets
min_quality, avg_quality

## Model Parameters
estimators=600, learning_rate=0.03, num_leaves=31, random_state=42

## Features
Feature count: 125

```text
size_factor
maximum_refinement
feature_file_size_bytes
feature_bbox_dx
feature_bbox_dy
feature_bbox_dz
feature_bbox_diag
feature_bbox_aspect_ratio
feature_solid_count
feature_shell_count
feature_face_count
feature_edge_count
feature_vertex_count
feature_edge_length_count
feature_edge_length_min
feature_edge_length_p01
feature_edge_length_p05
feature_edge_length_p10
feature_edge_length_median
feature_edge_length_p90
feature_edge_length_max
feature_geometry_noise_floor
feature_degenerate_edge_count_lt_noise_floor
feature_degenerate_edge_ratio_lt_noise_floor
feature_effective_edge_length_count
feature_effective_edge_length_min
feature_effective_edge_length_p01
feature_effective_edge_length_p05
feature_effective_edge_length_p10
feature_effective_edge_length_median
feature_effective_edge_length_p90
feature_effective_edge_length_max
feature_face_area_count
feature_face_area_min
feature_face_area_p01
feature_face_area_p05
feature_face_area_p10
feature_face_area_median
feature_face_area_p90
feature_face_area_max
feature_face_aspect_proxy_count
feature_face_aspect_proxy_p90
feature_face_aspect_proxy_p95
feature_face_aspect_proxy_max
feature_circle_radius_count
feature_circle_radius_min
feature_circle_radius_p05
feature_circle_radius_median
feature_circle_radius_max
feature_cylinder_radius_count
feature_cylinder_radius_min
feature_cylinder_radius_p05
feature_cylinder_radius_median
feature_cylinder_radius_max
feature_small_feature_size_estimate
feature_small_feature_ratio_to_bbox
feature_small_edge_count_lt_0_001_bbox
feature_small_edge_ratio_lt_0_001_bbox
feature_small_edge_count_lt_0_005_bbox
feature_small_edge_ratio_lt_0_005_bbox
feature_small_face_count_lt_0_0001_bbox_area
feature_small_face_ratio_lt_0_0001_bbox_area
feature_curved_entity_count
feature_curved_entity_ratio
feature_suggested_small_feature_tolerance_start
feature_suggested_min_aspect_ratio_start
feature_bbox_max_x
feature_bbox_max_y
feature_bbox_max_z
feature_bbox_min_x
feature_bbox_min_y
feature_bbox_min_z
feature_circle_radius_mean
feature_circle_radius_p01
feature_circle_radius_p10
feature_circle_radius_p90
feature_circle_radius_p95
feature_circle_radius_p99
feature_cylinder_radius_mean
feature_cylinder_radius_p01
feature_cylinder_radius_p10
feature_cylinder_radius_p90
feature_cylinder_radius_p95
feature_cylinder_radius_p99
feature_edge_length_mean
feature_edge_length_p95
feature_edge_length_p99
feature_effective_edge_length_mean
feature_effective_edge_length_p95
feature_effective_edge_length_p99
feature_effective_face_area_count
feature_effective_face_area_max
feature_effective_face_area_mean
feature_effective_face_area_median
feature_effective_face_area_min
feature_effective_face_area_p01
feature_effective_face_area_p05
feature_effective_face_area_p10
feature_effective_face_area_p90
feature_effective_face_area_p95
feature_effective_face_area_p99
feature_face_area_mean
feature_face_area_p95
feature_face_area_p99
feature_face_aspect_proxy_mean
feature_face_aspect_proxy_median
feature_face_aspect_proxy_min
feature_face_aspect_proxy_p01
feature_face_aspect_proxy_p05
feature_face_aspect_proxy_p10
feature_face_aspect_proxy_p99
feature_freecad_curve_bsplinecurve_count
feature_freecad_curve_circle_count
feature_freecad_curve_ellipse_count
feature_freecad_curve_line_count
feature_freecad_surface_bsplinesurface_count
feature_freecad_surface_cone_count
feature_freecad_surface_cylinder_count
feature_freecad_surface_plane_count
feature_freecad_surface_sphere_count
feature_freecad_surface_surfaceofextrusion_count
feature_freecad_surface_surfaceofrevolution_count
feature_freecad_surface_toroid_count
feature_surface_area
feature_volume
```

## Regression Metrics
| target      | fold    |   rows |       mae |      rmse |       r2 |   spearman_corr |   pearson_corr |   median_absolute_error |   target_mean |   target_std |
|:------------|:--------|-------:|----------:|----------:|---------:|----------------:|---------------:|------------------------:|--------------:|-------------:|
| min_quality | overall |   4501 | 0.0337639 | 0.0453073 | 0.404564 |        0.626685 |       0.638838 |               0.0254364 |      0.145492 |    0.0587217 |
| avg_quality | overall |   4501 | 0.0233765 | 0.0526729 | 0.506732 |        0.523414 |       0.716039 |               0.0096497 |      0.576857 |    0.0750056 |

## Ranking Metrics
| ranking_strategy             |   geometries |   top_1_hit_rate |   near_optimal_top_1_rate |   top_3_hit_rate |   near_optimal_top_3_rate |   top_5_hit_rate |   near_optimal_top_5_rate |   top_10_hit_rate |   near_optimal_top_10_rate |      mrr |   mean_actual_rank_of_predicted_top1 |   mean_min_quality_regret |   median_min_quality_regret |   mean_avg_quality_regret |   median_avg_quality_regret |   mean_primary_regret |
|:-----------------------------|-------------:|-----------------:|--------------------------:|-----------------:|--------------------------:|-----------------:|--------------------------:|------------------:|---------------------------:|---------:|-------------------------------------:|--------------------------:|----------------------------:|--------------------------:|----------------------------:|----------------------:|
| configured_primary_secondary |          501 |         0.293413 |                  0.58483  |         0.608782 |                  0.842315 |         0.784431 |                  0.938124 |                 1 |                          1 | 0.48552  |                              3.67066 |                 0.0226639 |                   0.0147034 |                 0.0182566 |                  0.00552933 |             0.0226639 |
| min_quality_only             |          501 |         0.293413 |                  0.58483  |         0.608782 |                  0.842315 |         0.784431 |                  0.938124 |                 1 |                          1 | 0.48552  |                              3.67066 |                 0.0226639 |                   0.0147034 |                 0.0182566 |                  0.00552933 |             0.0226639 |
| avg_quality_only             |          501 |         0.217565 |                  0.497006 |         0.530938 |                  0.780439 |         0.676647 |                  0.876248 |                 1 |                          1 | 0.424998 |                              3.99202 |                 0.0274076 |                   0.0202405 |                 0.011046  |                  0.00520507 |             0.0274076 |
| swapped_primary_secondary    |          501 |         0.217565 |                  0.497006 |         0.530938 |                  0.780439 |         0.676647 |                  0.876248 |                 1 |                          1 | 0.424998 |                              3.99202 |                 0.0274076 |                   0.0202405 |                 0.011046  |                  0.00520507 |             0.0274076 |

## Ranking Strategy Comparison
| ranking_strategy             |   geometries |   top_1_hit_rate |   near_optimal_top_1_rate |   top_3_hit_rate |   near_optimal_top_3_rate |   top_5_hit_rate |   near_optimal_top_5_rate |   top_10_hit_rate |   near_optimal_top_10_rate |      mrr |   mean_actual_rank_of_predicted_top1 |   mean_min_quality_regret |   median_min_quality_regret |   mean_avg_quality_regret |   median_avg_quality_regret |   mean_primary_regret |
|:-----------------------------|-------------:|-----------------:|--------------------------:|-----------------:|--------------------------:|-----------------:|--------------------------:|------------------:|---------------------------:|---------:|-------------------------------------:|--------------------------:|----------------------------:|--------------------------:|----------------------------:|----------------------:|
| configured_primary_secondary |          501 |         0.293413 |                  0.58483  |         0.608782 |                  0.842315 |         0.784431 |                  0.938124 |                 1 |                          1 | 0.48552  |                              3.67066 |                 0.0226639 |                   0.0147034 |                 0.0182566 |                  0.00552933 |             0.0226639 |
| min_quality_only             |          501 |         0.293413 |                  0.58483  |         0.608782 |                  0.842315 |         0.784431 |                  0.938124 |                 1 |                          1 | 0.48552  |                              3.67066 |                 0.0226639 |                   0.0147034 |                 0.0182566 |                  0.00552933 |             0.0226639 |
| avg_quality_only             |          501 |         0.217565 |                  0.497006 |         0.530938 |                  0.780439 |         0.676647 |                  0.876248 |                 1 |                          1 | 0.424998 |                              3.99202 |                 0.0274076 |                   0.0202405 |                 0.011046  |                  0.00520507 |             0.0274076 |
| swapped_primary_secondary    |          501 |         0.217565 |                  0.497006 |         0.530938 |                  0.780439 |         0.676647 |                  0.876248 |                 1 |                          1 | 0.424998 |                              3.99202 |                 0.0274076 |                   0.0202405 |                 0.011046  |                  0.00520507 |             0.0274076 |

## Round-Based Feature Pruning
|   round |   removed_features_count | removed_feature                                   |   remaining_features |   remaining_cad_features |   mean_r2 |   mean_rmse |   mean_mae |
|--------:|-------------------------:|:--------------------------------------------------|---------------------:|-------------------------:|----------:|------------:|-----------:|
|       0 |                        0 |                                                   |                  125 |                      123 |  0.435516 |   0.0499547 |  0.0297123 |
|       1 |                        1 | feature_effective_face_area_count                 |                  124 |                      122 |  0.437347 |   0.0498053 |  0.029744  |
|       2 |                        2 | feature_face_aspect_proxy_count                   |                  123 |                      121 |  0.431102 |   0.0501411 |  0.0298783 |
|       3 |                        3 | feature_effective_face_area_p05                   |                  122 |                      120 |  0.430256 |   0.050144  |  0.0300195 |
|       4 |                        4 | feature_degenerate_edge_count_lt_noise_floor      |                  121 |                      119 |  0.43283  |   0.0500204 |  0.0298455 |
|       5 |                        5 | feature_effective_edge_length_p99                 |                  120 |                      118 |  0.435009 |   0.0499686 |  0.0297547 |
|       6 |                        6 | feature_circle_radius_p01                         |                  119 |                      117 |  0.434903 |   0.0499907 |  0.0297262 |
|       7 |                        7 | feature_circle_radius_p99                         |                  118 |                      116 |  0.43303  |   0.0500398 |  0.0299142 |
|       8 |                        8 | feature_freecad_surface_sphere_count              |                  117 |                      115 |  0.430763 |   0.0501331 |  0.0298447 |
|       9 |                        9 | feature_effective_face_area_p01                   |                  116 |                      114 |  0.434373 |   0.0499723 |  0.0297292 |
|      10 |                       10 | feature_freecad_surface_surfaceofextrusion_count  |                  115 |                      113 |  0.431132 |   0.0501231 |  0.0297464 |
|      11 |                       11 | feature_shell_count                               |                  114 |                      112 |  0.431132 |   0.0501231 |  0.0297464 |
|      12 |                       12 | feature_solid_count                               |                  113 |                      111 |  0.431132 |   0.0501231 |  0.0297464 |
|      13 |                       13 | feature_freecad_surface_surfaceofrevolution_count |                  112 |                      110 |  0.433017 |   0.0500541 |  0.0297814 |
|      14 |                       14 | feature_suggested_min_aspect_ratio_start          |                  111 |                      109 |  0.424981 |   0.0504258 |  0.0299503 |
|      15 |                       15 | feature_effective_edge_length_count               |                  110 |                      108 |  0.435046 |   0.0499585 |  0.0297993 |
|      16 |                       16 | feature_effective_face_area_max                   |                  109 |                      107 |  0.431987 |   0.0500488 |  0.0298728 |
|      17 |                       17 | feature_suggested_small_feature_tolerance_start   |                  108 |                      106 |  0.430271 |   0.0501866 |  0.0298343 |
|      18 |                       18 | feature_cylinder_radius_p01                       |                  107 |                      105 |  0.434313 |   0.0499867 |  0.0296618 |
|      19 |                       19 | feature_face_area_p99                             |                  106 |                      104 |  0.430929 |   0.0501615 |  0.0297403 |
Quality graph: `feature_ablation/round_based_pruning/round_based_pruning_quality_vs_removed_features.png`
Quality CSV: `feature_ablation/round_based_pruning/round_based_pruning_quality_by_round.csv`

Removed feature relevance:
|   round | removed_feature                                   | feature_family            |   normalized_gain_importance_mean |   mean_r2_before |   mean_r2_after |   mean_r2_delta |
|--------:|:--------------------------------------------------|:--------------------------|----------------------------------:|-----------------:|----------------:|----------------:|
|       1 | feature_effective_face_area_count                 | face_areas                |                       0           |         0.435516 |        0.437347 |     0.00183155  |
|       2 | feature_face_aspect_proxy_count                   | face_aspect               |                       0           |         0.437347 |        0.431102 |    -0.006245    |
|       3 | feature_effective_face_area_p05                   | face_areas                |                       0           |         0.431102 |        0.430256 |    -0.000846649 |
|       4 | feature_degenerate_edge_count_lt_noise_floor      | edge_lengths              |                       0           |         0.430256 |        0.43283  |     0.00257415  |
|       5 | feature_effective_edge_length_p99                 | edge_lengths              |                       0           |         0.43283  |        0.435009 |     0.00217895  |
|       6 | feature_circle_radius_p01                         | radii                     |                       0           |         0.435009 |        0.434903 |    -0.000105556 |
|       7 | feature_circle_radius_p99                         | radii                     |                       0           |         0.434903 |        0.43303  |    -0.00187338  |
|       8 | feature_freecad_surface_sphere_count              | curvature_and_type_counts |                       0           |         0.43303  |        0.430763 |    -0.00226642  |
|       9 | feature_effective_face_area_p01                   | face_areas                |                       0           |         0.430763 |        0.434373 |     0.0036102   |
|      10 | feature_freecad_surface_surfaceofextrusion_count  | curvature_and_type_counts |                       0           |         0.434373 |        0.431132 |    -0.00324149  |
|      11 | feature_shell_count                               | topology_counts           |                       0           |         0.431132 |        0.431132 |     0           |
|      12 | feature_solid_count                               | topology_counts           |                       0           |         0.431132 |        0.431132 |     0           |
|      13 | feature_freecad_surface_surfaceofrevolution_count | curvature_and_type_counts |                       5.56507e-06 |         0.431132 |        0.433017 |     0.00188455  |
|      14 | feature_suggested_min_aspect_ratio_start          | parameter_hints           |                       9.33417e-06 |         0.433017 |        0.424981 |    -0.0080351   |
|      15 | feature_effective_edge_length_count               | edge_lengths              |                       0           |         0.424981 |        0.435046 |     0.0100649   |
|      16 | feature_effective_face_area_max                   | face_areas                |                       6.78842e-05 |         0.435046 |        0.431987 |    -0.00305952  |
|      17 | feature_suggested_small_feature_tolerance_start   | parameter_hints           |                       6.76765e-05 |         0.431987 |        0.430271 |    -0.00171613  |
|      18 | feature_cylinder_radius_p01                       | radii                     |                       3.33392e-05 |         0.430271 |        0.434313 |     0.00404207  |
|      19 | feature_face_area_p99                             | face_areas                |                       3.54489e-05 |         0.434313 |        0.430929 |    -0.00338319  |
|      20 | feature_face_area_p95                             | face_areas                |                       1.26338e-05 |         0.430929 |        0.425453 |    -0.00547669  |
Relevance CSV: `feature_ablation/round_based_pruning/round_based_pruning_removed_feature_relevance.csv`

## Recommendation
Best observed strategy by sorted summary: `configured_primary_secondary`. Use Top-k metrics before relying on Top-1. If Top-1 hit rate is weak but Top-3/Top-5 is strong, run the top candidates instead of a single recommendation.

## Feature Importance
### min_quality - gain top 15
| feature                                |   importance | importance_type   |
|:---------------------------------------|-------------:|:------------------|
| feature_small_feature_ratio_to_bbox    |     55.0605  | gain              |
| feature_curved_entity_count            |     16.6394  | gain              |
| feature_bbox_aspect_ratio              |      9.73679 | gain              |
| feature_small_edge_ratio_lt_0_005_bbox |      8.79193 | gain              |
| feature_bbox_dz                        |      8.33163 | gain              |
| feature_file_size_bytes                |      6.61305 | gain              |
| feature_bbox_min_x                     |      6.36577 | gain              |
| size_factor                            |      5.47031 | gain              |
| feature_bbox_dx                        |      4.6567  | gain              |
| maximum_refinement                     |      4.18287 | gain              |
| feature_face_area_min                  |      3.95577 | gain              |
| feature_bbox_max_z                     |      3.92381 | gain              |
| feature_bbox_min_y                     |      3.39068 | gain              |
| feature_face_aspect_proxy_p90          |      3.3067  | gain              |
| feature_face_aspect_proxy_median       |      3.13363 | gain              |

### avg_quality - gain top 15
| feature                                |   importance | importance_type   |
|:---------------------------------------|-------------:|:------------------|
| feature_small_edge_ratio_lt_0_005_bbox |    108.678   | gain              |
| maximum_refinement                     |     45.0145  | gain              |
| feature_bbox_min_x                     |     39.3287  | gain              |
| size_factor                            |     39.1215  | gain              |
| feature_bbox_max_z                     |     29.4908  | gain              |
| feature_face_aspect_proxy_mean         |     13.066   | gain              |
| feature_bbox_aspect_ratio              |     11.7956  | gain              |
| feature_bbox_dz                        |     11.1095  | gain              |
| feature_face_aspect_proxy_p95          |     10.0161  | gain              |
| feature_edge_length_p90                |      8.82512 | gain              |
| feature_face_aspect_proxy_p90          |      6.08094 | gain              |
| feature_face_aspect_proxy_min          |      5.94581 | gain              |
| feature_bbox_min_y                     |      5.27069 | gain              |
| feature_face_area_p90                  |      5.201   | gain              |
| feature_bbox_dx                        |      4.16744 | gain              |

## Notes
- No mesh_score or combined score is used.
- Failed runs without quality values are excluded from the quality regressions.
- GroupKFold keeps all runs from one geometry in the same fold.
- Final recommendations are model predictions over observed parameter combinations.