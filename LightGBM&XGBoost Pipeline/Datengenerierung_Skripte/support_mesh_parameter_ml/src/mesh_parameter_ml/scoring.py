"""Utility scoring for mesh runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import configured_path, resolve_path
from .io_utils import read_dataframe, write_dataframe


def compute_scores(mesh_features: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Compute component scores and final mesh_score."""
    df = mesh_features.copy()
    weights = config.get("scoring", {}).get("weights", {})
    df["mesh_success"] = df.get("mesh_success", False).fillna(False).astype(bool)
    df["gmsh_success"] = df.get("gmsh_success", False).fillna(False).astype(bool)
    df["failure_penalty"] = (~(df["mesh_success"] & df["gmsh_success"])).astype(float)

    element_log = np.log1p(pd.to_numeric(df.get("element_count", 0), errors="coerce").fillna(0).clip(lower=0))
    runtime_log = np.log1p(pd.to_numeric(df.get("runtime_sec", 0), errors="coerce").fillna(0).clip(lower=0))
    df["element_cost_norm"] = _robust_norm(element_log)
    df["runtime_cost_norm"] = _robust_norm(runtime_log)

    aspect_p05 = _num(df, "aspect_quality_p05")
    aspect_mean = _num(df, "aspect_quality_mean")
    aspect_ratio_p95 = _num(df, "aspect_ratio_p95").fillna(1.0).clip(lower=1.0)
    bad5 = _num(df, "bad_aspect_ratio_ratio_gt_5").fillna(1.0)
    bad10 = _num(df, "bad_aspect_ratio_ratio_gt_10").fillna(1.0)
    success = df["mesh_success"].astype(float)

    df["quality_score"] = (
        weights.get("mesh_success", 100.0) * success
        + weights.get("aspect_quality_p05", 60.0) * aspect_p05.fillna(0)
        + weights.get("aspect_quality_mean", 25.0) * aspect_mean.fillna(0)
        + weights.get("aspect_ratio_p95_log", -5.0) * np.log1p(aspect_ratio_p95)
        + weights.get("bad_aspect_ratio_ratio_gt_5", -20.0) * bad5
        + weights.get("bad_aspect_ratio_ratio_gt_10", -40.0) * bad10
    )
    df["runtime_penalty"] = weights.get("runtime_cost_norm", -1.0) * df["runtime_cost_norm"]
    df["element_penalty"] = weights.get("element_cost_norm", -2.0) * df["element_cost_norm"]
    df["mesh_score"] = (
        df["quality_score"]
        + df["runtime_penalty"]
        + df["element_penalty"]
        + weights.get("failure_penalty", -100.0) * df["failure_penalty"]
    )
    return df


def score_runs(
    mesh_features_path: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Load mesh features, score runs and export scored_runs."""
    mesh_features = read_dataframe(resolve_path(config, mesh_features_path))
    if mesh_features.empty:
        raise ValueError("mesh_features ist leer; Scoring kann nicht ausgeführt werden.")
    scored = compute_scores(mesh_features, config)
    out = resolve_path(config, out_dir)
    write_dataframe(scored, out / "scored_runs.parquet")
    write_dataframe(scored, out / "scored_runs.csv")
    return scored


def _num(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce") if column in df.columns else pd.Series(np.nan, index=df.index)


def _robust_norm(values: pd.Series) -> pd.Series:
    arr = pd.to_numeric(values, errors="coerce").fillna(0)
    finite = arr[np.isfinite(arr)]
    if finite.empty:
        return pd.Series(0.0, index=values.index)
    scale = float(np.percentile(finite, 95))
    if scale <= 0:
        return pd.Series(0.0, index=values.index)
    return (arr / scale).clip(lower=0)


def score_runs_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Score runs using configured paths."""
    return score_runs(
        configured_path(config, "processed_dir") / "mesh_features.parquet",
        configured_path(config, "processed_dir"),
        config,
    )
