"""Policy layer combining gate, ranker and auxiliary model predictions."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ..config import configured_path, resolve_path
from ..gmsh_sweep import PARAMETER_COLUMNS, is_standard_parameters
from ..io_utils import read_dataframe, write_dataframe
from .auxiliary import predict_auxiliary
from .ranker import predict_ranker_scores

LOGGER = logging.getLogger(__name__)

AUXILIARY_FILES = {
    "failure_model": "predicted_failure_probability",
    "runtime_model": "predicted_runtime_sec",
    "element_count_model": "predicted_element_count",
    "lift_model": "predicted_delta_vs_standard_baseline",
}


def apply_policy(
    dataset_path: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    config: dict[str, Any],
    split_filter: list[str] | None = None,
) -> pd.DataFrame:
    """Apply the trained policy to a dataset and export recommendations."""
    df = read_dataframe(resolve_path(config, dataset_path)).copy()
    if split_filter:
        df = df[df["split"].isin(split_filter)].copy()
    if df.empty:
        raise ValueError("Dataset ist leer; Policy kann nicht angewendet werden.")
    df = add_model_predictions(df, models_dir, config)
    recommendations = build_policy_recommendations(df, config, models_dir=models_dir)
    reports = resolve_path(config, reports_dir)
    write_dataframe(recommendations, reports / "policy_recommendations.csv")
    return recommendations


def add_model_predictions(df: pd.DataFrame, models_dir: str | Path, config: dict[str, Any]) -> pd.DataFrame:
    """Add gate, ranker and auxiliary predictions to candidate rows."""
    result = df.copy()
    models = resolve_path(config, models_dir)
    gate_path = models / "standard_gate.joblib"
    if gate_path.exists():
        gate = joblib.load(gate_path)
        proba = gate["model"].predict_proba(result[gate["features"]])
        classes = list(getattr(gate["model"], "classes_", gate["model"].named_steps["model"].classes_))
        positive_index = classes.index(1) if 1 in classes else -1
        result["p_standard_good_enough"] = proba[:, positive_index] if proba.shape[1] > 1 else float(classes[0])
    else:
        LOGGER.warning("standard_gate.joblib fehlt; nutze Zielspalte als Fallback für p_standard_good_enough.")
        result["p_standard_good_enough"] = result.get("standard_is_good_enough", False).astype(float)

    ranker_path = models / "ranker.joblib"
    if ranker_path.exists():
        ranker = joblib.load(ranker_path)
        result["ranker_score"] = predict_ranker_scores(ranker, result)
    else:
        LOGGER.warning("ranker.joblib fehlt; nutze mesh_score als Fallback-Ranker.")
        result["ranker_score"] = pd.to_numeric(result.get("mesh_score", 0.0), errors="coerce").fillna(0.0)

    for model_name, column in AUXILIARY_FILES.items():
        model_path = models / f"{model_name}.joblib"
        if model_path.exists():
            artifact = joblib.load(model_path)
            result[column] = predict_auxiliary(artifact, result)
        elif column not in result.columns:
            result[column] = np.nan
    return result


def build_policy_recommendations(
    scored_candidates: pd.DataFrame,
    config: dict[str, Any],
    models_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Build long-form policy recommendations per file."""
    df = scored_candidates.copy()
    df["is_standard_candidate"] = df.apply(lambda row: is_standard_parameters(row.to_dict(), config), axis=1)
    threshold_high = _policy_threshold_high(config, models_dir)
    threshold_low = float(config.get("policy", {}).get("threshold_low", 0.50))
    rows: list[dict[str, Any]] = []
    for file_name, group in df.groupby("file", sort=False):
        p_good = float(pd.to_numeric(group["p_standard_good_enough"], errors="coerce").mean())
        standard_rows = group[group["is_standard_candidate"]]
        if standard_rows.empty:
            standard = group.sort_values("ranker_score", ascending=False).head(1)
        else:
            standard = standard_rows.head(1)

        if p_good >= threshold_high:
            policy_name = "standard_only"
            top_n = 0
        elif p_good >= threshold_low:
            policy_name = "standard_plus_top2"
            top_n = 2
        else:
            policy_name = "standard_plus_top3"
            top_n = 3

        selected = []
        selected_ids = set()
        for _, row in standard.iterrows():
            selected.append(row)
            selected_ids.add(str(row["candidate_id"]))
        ranked = group.sort_values("ranker_score", ascending=False)
        for _, row in ranked.iterrows():
            if len(selected) >= 1 + top_n:
                break
            cid = str(row["candidate_id"])
            if cid in selected_ids:
                continue
            selected.append(row)
            selected_ids.add(cid)

        confidence = _recommendation_confidence(p_good, threshold_low, threshold_high, policy_name)
        for rank, row in enumerate(selected, start=1):
            output = {
                "file": file_name,
                "recommended_policy": policy_name,
                "p_standard_good_enough": p_good,
                "recommended_candidate_rank": rank,
                "candidate_id": row.get("candidate_id"),
                "ranker_score": row.get("ranker_score", np.nan),
                "predicted_failure_probability": row.get("predicted_failure_probability", np.nan),
                "predicted_runtime_sec": row.get("predicted_runtime_sec", np.nan),
                "predicted_element_count": row.get("predicted_element_count", np.nan),
                "predicted_delta_vs_standard_baseline": row.get("predicted_delta_vs_standard_baseline", np.nan),
                "recommendation_confidence": confidence,
            }
            output.update({column: row.get(column) for column in PARAMETER_COLUMNS})
            rows.append(output)
    return pd.DataFrame(rows)


def _policy_threshold_high(config: dict[str, Any], models_dir: str | Path | None) -> float:
    configured = config.get("policy", {}).get("threshold_high")
    if configured is not None:
        return float(configured)
    fallback = float(config.get("gate", {}).get("fallback_threshold", 0.80))
    if models_dir is None:
        return fallback
    path = Path(models_dir)
    if not path.is_absolute():
        path = resolve_path(config, path)
    gate_path = path / "standard_gate.joblib"
    if gate_path.exists():
        try:
            gate = joblib.load(gate_path)
            return float(gate.get("best_threshold", fallback))
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Gate-Schwelle konnte nicht gelesen werden: %s", exc)
    return fallback


def _recommendation_confidence(p_good: float, low: float, high: float, policy_name: str) -> float:
    if policy_name == "standard_only":
        return float(np.clip((p_good - high) / max(1e-12, 1.0 - high), 0.0, 1.0))
    if policy_name == "standard_plus_top3":
        return float(np.clip((low - p_good) / max(1e-12, low), 0.0, 1.0))
    center = (low + high) / 2.0
    half_width = max((high - low) / 2.0, 1e-12)
    return float(np.clip(1.0 - abs(p_good - center) / half_width, 0.0, 1.0))


def apply_policy_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Apply policy using configured paths."""
    return apply_policy(
        configured_path(config, "processed_dir") / "ml_dataset.parquet",
        configured_path(config, "models_dir"),
        configured_path(config, "reports_dir"),
        config,
    )
