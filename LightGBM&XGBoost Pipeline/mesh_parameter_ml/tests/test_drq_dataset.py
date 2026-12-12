from __future__ import annotations

import pandas as pd

from mesh_parameter_ml.drq_dataset import build_drq_training_dataset


def test_build_drq_training_dataset(tmp_path) -> None:
    config = {
        "_project_root": str(tmp_path),
        "paths": {"processed_dir": str(tmp_path)},
        "dataset": {"standard_good_enough_abs_tol": 0.05, "standard_good_enough_rel_tol": 0.01},
        "drq": {
            "standard_candidate": {
                "size_factor": 1.0,
                "target_quality": 0.3,
                "maximum_refinement": 10,
            }
        },
        "drq_scoring": {
            "weights": {
                "mesh_success": 100.0,
                "aspect_quality_p05": 60.0,
                "aspect_quality_mean": 25.0,
                "element_cost_norm": 0.0,
                "runtime_cost_norm": 0.0,
                "failure_penalty": -100.0,
            }
        },
        "split": {"train_ratio": 1.0, "val_ratio": 0.0, "test_ratio": 0.0},
        "random_seed": 1,
    }
    drq_rows = [
        {
            "geometry": "part.step",
            "geometry_path": str(tmp_path / "part.step"),
            "geometry_type": "solid",
            "geometry_screening_status": "accepted_for_meshing",
            "geometry_screening_reason": "ok",
            "size_factor": 1.0,
            "target_quality": 0.3,
            "maximum_refinement": 10,
            "min_quality": 0.4,
            "avg_quality": 0.6,
            "num_elements": 100,
            "num_nodes": 50,
            "runtime_seconds": 1.0,
            "status": "ok",
            "error": "",
        },
        {
            "geometry": "part.step",
            "geometry_path": str(tmp_path / "part.step"),
            "geometry_type": "solid",
            "geometry_screening_status": "accepted_for_meshing",
            "geometry_screening_reason": "ok",
            "size_factor": 0.5,
            "target_quality": 0.3,
            "maximum_refinement": 10,
            "min_quality": 0.7,
            "avg_quality": 0.8,
            "num_elements": 150,
            "num_nodes": 80,
            "runtime_seconds": 2.0,
            "status": "ok",
            "error": "",
        },
        {
            "geometry": "skipped.step",
            "geometry_path": str(tmp_path / "skipped.step"),
            "geometry_type": "unknown",
            "geometry_screening_status": "skipped_before_meshing",
            "geometry_screening_reason": "skip",
            "size_factor": "",
            "target_quality": "",
            "maximum_refinement": "",
            "min_quality": "",
            "avg_quality": "",
            "num_elements": "",
            "num_nodes": "",
            "runtime_seconds": "",
            "status": "skipped_geometry",
            "error": "skip",
        },
    ]
    drq_path = tmp_path / "mesh_quality_summary.csv"
    geometry_path = tmp_path / "geometry_features.csv"
    clusters_path = tmp_path / "geometry_clusters.csv"
    pd.DataFrame(drq_rows).to_csv(drq_path, index=False)
    pd.DataFrame([{"file": "part.step", "file_size_bytes": 1000, "bbox_diag": 2.0}]).to_csv(geometry_path, index=False)
    pd.DataFrame([{"file": "part.step", "geometry_cluster": 3, "cluster_distance": 0.1}]).to_csv(
        clusters_path,
        index=False,
    )

    dataset = build_drq_training_dataset(
        drq_path,
        geometry_path,
        tmp_path,
        config,
        geometry_clusters_path=clusters_path,
    )

    assert len(dataset) == 2
    assert (tmp_path / "merged_drq_lightgbm_training.csv").exists()
    assert "bbox_diag" in dataset.columns
    assert "geometry_cluster" in dataset.columns
    assert dataset["geometry_cluster"].iloc[0] == 3
    assert bool(dataset.loc[dataset["size_factor"] == 0.5, "is_observed_best"].iloc[0]) is True
    standard = dataset.loc[dataset["is_standard_candidate"]].iloc[0]
    assert bool(standard["standard_is_good_enough"]) is False
    assert bool(standard["has_improvement_opportunity"]) is True
