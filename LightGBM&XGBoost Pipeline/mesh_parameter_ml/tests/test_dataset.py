from __future__ import annotations

import pandas as pd

from mesh_parameter_ml.dataset import build_ml_dataset
from mesh_parameter_ml.gmsh_sweep import PARAMETER_COLUMNS, candidate_id, standard_candidate


def _candidate(**overrides):
    params = standard_candidate({"sweep": {}})
    params.update(overrides)
    params["candidate_id"] = candidate_id(params)
    return params


def test_dataset_targets(tmp_path) -> None:
    config = {
        "_project_root": str(tmp_path),
        "dataset": {"standard_good_enough_abs_tol": 0.05, "standard_good_enough_rel_tol": 0.01},
        "split": {"train_ratio": 1.0, "val_ratio": 0.0, "test_ratio": 0.0},
        "random_seed": 1,
        "paths": {"processed_dir": str(tmp_path)},
    }
    standard = _candidate()
    better = _candidate(detectionMode="curvature", curvaturePoints=12)
    worse = _candidate(meshSizeMaxFactor=4.0)
    rows = []
    for params, score in [(standard, 10.0), (better, 12.0), (worse, 8.0)]:
        row = {"file": "part.step", "mesh_score": score, "gmsh_success": True, "mesh_success": True}
        row.update({column: params[column] for column in PARAMETER_COLUMNS})
        row["candidate_id"] = params["candidate_id"]
        rows.append(row)
    scored_path = tmp_path / "scored_runs.csv"
    geometry_path = tmp_path / "geometry_features.csv"
    pd.DataFrame(rows).to_csv(scored_path, index=False)
    pd.DataFrame([{"file": "part.step", "file_size_bytes": 100, "bbox_diag": 1.0}]).to_csv(geometry_path, index=False)

    dataset = build_ml_dataset(scored_path, geometry_path, tmp_path, config)
    standard_row = dataset[dataset["candidate_id"] == standard["candidate_id"]].iloc[0]
    best_row = dataset[dataset["candidate_id"] == better["candidate_id"]].iloc[0]

    assert standard_row["gap_to_observed_best"] == 2.0
    assert standard_row["relative_regret_to_best"] == 0.5
    assert bool(standard_row["standard_is_good_enough"]) is False
    assert bool(standard_row["has_improvement_opportunity"]) is True
    assert bool(best_row["is_observed_best"]) is True
