from __future__ import annotations

import pandas as pd

from mesh_parameter_ml.scoring import compute_scores


def test_better_mesh_quality_gets_higher_score() -> None:
    config = {"scoring": {"weights": {}}}
    df = pd.DataFrame(
        [
            {
                "run_id": "bad",
                "gmsh_success": True,
                "mesh_success": True,
                "aspect_quality_p05": 0.10,
                "aspect_quality_mean": 0.20,
                "aspect_ratio_p95": 12.0,
                "bad_aspect_ratio_ratio_gt_5": 0.50,
                "bad_aspect_ratio_ratio_gt_10": 0.20,
                "element_count": 10_000,
                "runtime_sec": 10.0,
            },
            {
                "run_id": "good",
                "gmsh_success": True,
                "mesh_success": True,
                "aspect_quality_p05": 0.70,
                "aspect_quality_mean": 0.80,
                "aspect_ratio_p95": 2.0,
                "bad_aspect_ratio_ratio_gt_5": 0.01,
                "bad_aspect_ratio_ratio_gt_10": 0.0,
                "element_count": 10_000,
                "runtime_sec": 10.0,
            },
        ]
    )
    scored = compute_scores(df, config).set_index("run_id")
    assert scored.loc["good", "mesh_score"] > scored.loc["bad", "mesh_score"]
