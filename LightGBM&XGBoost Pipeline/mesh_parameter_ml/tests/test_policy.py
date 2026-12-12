from __future__ import annotations

import pandas as pd

from mesh_parameter_ml.gmsh_sweep import PARAMETER_COLUMNS, candidate_id, standard_candidate
from mesh_parameter_ml.models.policy import build_policy_recommendations


def _row(file_name: str, ranker_score: float, p_good: float, **overrides):
    params = standard_candidate({"sweep": {}})
    params.update(overrides)
    row = {
        "file": file_name,
        "candidate_id": candidate_id(params),
        "ranker_score": ranker_score,
        "p_standard_good_enough": p_good,
    }
    row.update({column: params[column] for column in PARAMETER_COLUMNS})
    return row


def test_standard_only_for_high_gate_probability() -> None:
    config = {"policy": {"threshold_high": 0.8, "threshold_low": 0.5}, "sweep": {}}
    df = pd.DataFrame(
        [
            _row("a.step", 100.0, 0.9),
            _row("a.step", 200.0, 0.9, detectionMode="curvature", curvaturePoints=12),
        ]
    )
    rec = build_policy_recommendations(df, config)
    assert len(rec) == 1
    assert rec.iloc[0]["recommended_policy"] == "standard_only"


def test_standard_plus_top3_for_low_gate_probability_without_duplicate_standard() -> None:
    config = {"policy": {"threshold_high": 0.8, "threshold_low": 0.5}, "sweep": {}}
    df = pd.DataFrame(
        [
            _row("a.step", 999.0, 0.2),
            _row("a.step", 10.0, 0.2, detectionMode="curvature", curvaturePoints=12),
            _row("a.step", 20.0, 0.2, detectionMode="small_features", smallFeatureToleranceRelative=0.05),
            _row("a.step", 30.0, 0.2, meshSizeMaxFactor=4.0),
            _row("a.step", 40.0, 0.2, keepWireEdges=True),
        ]
    )
    rec = build_policy_recommendations(df, config)
    assert rec.iloc[0]["recommended_policy"] == "standard_plus_top3"
    assert len(rec) == 4
    assert rec["candidate_id"].nunique() == 4
