"""Build LightGBM-ready datasets from Dr.Q/RESS mesh quality CSV files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import configured_path, resolve_path
from .dataset import assign_group_splits
from .io_utils import read_dataframe, stable_json_hash, write_dataframe

DRQ_PARAMETER_COLUMNS = ["size_factor", "target_quality", "maximum_refinement"]


def drq_standard_candidate(config: dict[str, Any]) -> dict[str, float | int]:
    """Return the configured Dr.Q baseline candidate."""
    candidate = dict(config.get("drq", {}).get("standard_candidate", {}))
    fallback: dict[str, float | int] = {
        "size_factor": 1.0,
        "target_quality": 0.3,
        "maximum_refinement": 10,
    }
    fallback.update(candidate)
    return {
        "size_factor": float(fallback["size_factor"]),
        "target_quality": float(fallback["target_quality"]),
        "maximum_refinement": int(fallback["maximum_refinement"]),
    }


def drq_candidate_id(parameters: dict[str, Any]) -> str:
    """Stable candidate ID based on Dr.Q parameter values."""
    payload = {
        "size_factor": round(float(parameters.get("size_factor")), 12),
        "target_quality": round(float(parameters.get("target_quality")), 12),
        "maximum_refinement": int(float(parameters.get("maximum_refinement"))),
    }
    return stable_json_hash(payload, prefix="drq_", length=12)


def drq_run_id(file_name: str, candidate_id: str) -> str:
    """Stable run ID for one file and Dr.Q candidate."""
    return stable_json_hash({"file": file_name, "candidate_id": candidate_id}, prefix="drqrun_", length=16)


def is_drq_standard_parameters(row: dict[str, Any] | pd.Series, config: dict[str, Any]) -> bool:
    """Return True when a row matches the Dr.Q baseline candidate."""
    std = drq_standard_candidate(config)
    try:
        return (
            np.isclose(float(row["size_factor"]), std["size_factor"])
            and np.isclose(float(row["target_quality"]), std["target_quality"])
            and int(float(row["maximum_refinement"])) == int(std["maximum_refinement"])
        )
    except (KeyError, TypeError, ValueError):
        return False


def build_drq_training_dataset(
    drq_results_path: str | Path,
    geometry_features_path: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
    geometry_clusters_path: str | Path | None = None,
) -> pd.DataFrame:
    """Merge Dr.Q results with geometry features and write a LightGBM CSV."""
    scored = normalize_and_score_drq_results(drq_results_path, config)
    geometry = read_dataframe(resolve_path(config, geometry_features_path))
    if scored.empty:
        raise ValueError("Dr.Q results contain no parameterized mesh runs.")
    if geometry.empty:
        raise ValueError("geometry_features is empty; cannot build Dr.Q training dataset.")

    out = resolve_path(config, out_dir)
    write_dataframe(scored, out / "drq_scored_runs.parquet")
    write_dataframe(scored, out / "drq_scored_runs.csv")

    dataset = _attach_file_targets(scored, config)
    geometry_cols = [column for column in geometry.columns if column != "file"]
    dataset = dataset.merge(geometry[["file", *geometry_cols]], on="file", how="left", suffixes=("", "_geometry"))

    clusters = _load_clusters(config, geometry_clusters_path)
    if clusters is not None and not clusters.empty:
        dataset = dataset.merge(clusters, on="file", how="left")
    elif "geometry_cluster" not in dataset.columns:
        dataset["geometry_cluster"] = -1
        dataset["cluster_distance"] = np.nan

    dataset["split"] = assign_group_splits(dataset["file"], config)
    write_dataframe(dataset, out / "drq_training_dataset.parquet")
    write_dataframe(dataset, out / "drq_training_dataset.csv")
    write_dataframe(dataset, out / "merged_drq_lightgbm_training.csv")
    return dataset


def normalize_and_score_drq_results(drq_results_path: str | Path, config: dict[str, Any]) -> pd.DataFrame:
    """Normalize Dr.Q CSV columns and compute a mesh_score."""
    raw = read_dataframe(resolve_path(config, drq_results_path)).copy()
    if raw.empty:
        return pd.DataFrame()
    if "geometry" not in raw.columns and "geometry_path" not in raw.columns:
        raise ValueError("Dr.Q CSV must contain 'geometry' or 'geometry_path'.")

    df = pd.DataFrame()
    df["file"] = _file_column(raw)
    df["file_path"] = raw.get("geometry_path", "").astype(str) if "geometry_path" in raw.columns else ""
    for column in ["geometry_type", "geometry_screening_status", "geometry_screening_reason", "status", "error"]:
        df[column] = raw.get(column, "").astype(str) if column in raw.columns else ""

    for column in DRQ_PARAMETER_COLUMNS:
        if column not in raw.columns:
            raise ValueError(f"Dr.Q CSV missing parameter column: {column}")
        df[column] = pd.to_numeric(raw[column], errors="coerce")

    has_parameters = df[DRQ_PARAMETER_COLUMNS].notna().all(axis=1)
    df = df[has_parameters].copy()
    if df.empty:
        return df
    df["maximum_refinement"] = df["maximum_refinement"].astype(int)

    df["min_quality"] = _numeric(raw.loc[df.index], "min_quality")
    df["avg_quality"] = _numeric(raw.loc[df.index], "avg_quality")
    df["num_elements"] = _numeric(raw.loc[df.index], "num_elements")
    df["num_nodes"] = _numeric(raw.loc[df.index], "num_nodes")
    df["runtime_seconds"] = _numeric(raw.loc[df.index], "runtime_seconds")

    df["drq_success"] = df["status"].str.lower().eq("ok")
    df["mesh_success"] = df["drq_success"]
    df["gmsh_success"] = df["drq_success"]
    df["mesh_error"] = df["error"]
    df["runtime_sec"] = df["runtime_seconds"]
    df["element_count"] = df["num_elements"]
    df["node_count"] = df["num_nodes"]
    df["aspect_quality_min"] = df["min_quality"]
    df["aspect_quality_p05"] = df["min_quality"]
    df["aspect_quality_mean"] = df["avg_quality"]
    df["aspect_quality_median"] = df["avg_quality"]

    df["candidate_id"] = df.apply(lambda row: drq_candidate_id(row.to_dict()), axis=1)
    df["run_id"] = [drq_run_id(file_name, candidate_id) for file_name, candidate_id in zip(df["file"], df["candidate_id"])]
    df["is_standard_candidate"] = df.apply(lambda row: is_drq_standard_parameters(row, config), axis=1)
    df = _compute_drq_scores(df, config)
    return df.drop_duplicates(["file", "candidate_id"], keep="last").reset_index(drop=True)


def _compute_drq_scores(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    result = df.copy()
    weights = config.get("drq_scoring", {}).get("weights", config.get("scoring", {}).get("weights", {}))
    success = result["drq_success"].astype(float)
    min_quality = pd.to_numeric(result["min_quality"], errors="coerce").fillna(0.0)
    avg_quality = pd.to_numeric(result["avg_quality"], errors="coerce").fillna(0.0)
    result["failure_penalty"] = (~result["drq_success"].astype(bool)).astype(float)
    result["element_cost_norm"] = _robust_norm(np.log1p(pd.to_numeric(result["num_elements"], errors="coerce").fillna(0).clip(lower=0)))
    result["runtime_cost_norm"] = _robust_norm(np.log1p(pd.to_numeric(result["runtime_seconds"], errors="coerce").fillna(0).clip(lower=0)))
    result["quality_score"] = (
        float(weights.get("mesh_success", 100.0)) * success
        + float(weights.get("aspect_quality_p05", 60.0)) * min_quality
        + float(weights.get("aspect_quality_mean", 25.0)) * avg_quality
    )
    result["runtime_penalty"] = float(weights.get("runtime_cost_norm", -1.0)) * result["runtime_cost_norm"]
    result["element_penalty"] = float(weights.get("element_cost_norm", -2.0)) * result["element_cost_norm"]
    result["mesh_score"] = (
        result["quality_score"]
        + result["runtime_penalty"]
        + result["element_penalty"]
        + float(weights.get("failure_penalty", -100.0)) * result["failure_penalty"]
    )
    return result


def _attach_file_targets(scored: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    file_stats = scored.groupby("file", dropna=False)["mesh_score"].agg(
        observed_best_score="max",
        observed_worst_score="min",
    )
    standard_scores = (
        scored.loc[scored["is_standard_candidate"]]
        .sort_values(["file", "mesh_score"], ascending=[True, False])
        .drop_duplicates("file")
        .set_index("file")["mesh_score"]
    )
    file_stats["standard_baseline_score"] = standard_scores
    missing_standard = file_stats["standard_baseline_score"].isna()
    if missing_standard.any():
        missing = ", ".join(file_stats.index[missing_standard].astype(str).head(5))
        raise ValueError(
            "Dr.Q standard candidate is missing for at least one file. "
            f"Check config drq.standard_candidate. Examples: {missing}"
        )
    file_stats["score_range_per_file"] = (
        file_stats["observed_best_score"] - file_stats["observed_worst_score"]
    ).fillna(0.0)
    file_stats = file_stats.reset_index()

    df = scored.merge(file_stats, on="file", how="left")
    df["gap_to_observed_best"] = df["observed_best_score"] - df["mesh_score"]
    score_range = pd.to_numeric(df["score_range_per_file"], errors="coerce").fillna(0.0)
    df["relative_regret_to_best"] = np.where(
        score_range.abs() <= 1e-12,
        0.0,
        df["gap_to_observed_best"].clip(lower=0) / score_range.replace(0, np.nan),
    )
    df["relative_regret_to_best"] = df["relative_regret_to_best"].fillna(0.0).clip(lower=0.0)
    df["is_observed_best"] = df["gap_to_observed_best"].abs() <= 1e-12
    df["delta_vs_standard_baseline"] = df["mesh_score"] - df["standard_baseline_score"]
    baseline_abs = df["standard_baseline_score"].abs().clip(lower=1e-12)
    df["relative_lift_vs_standard_baseline"] = df["delta_vs_standard_baseline"] / baseline_abs

    baseline_gap = df["observed_best_score"] - df["standard_baseline_score"]
    tol = _tolerance(df["observed_best_score"], config)
    df["is_better_than_standard"] = df["delta_vs_standard_baseline"] > tol
    df["standard_is_observed_best"] = baseline_gap.abs() <= 1e-12
    df["standard_is_good_enough"] = baseline_gap <= tol
    df["has_improvement_opportunity"] = baseline_gap > tol
    return df


def _load_clusters(config: dict[str, Any], geometry_clusters_path: str | Path | None) -> pd.DataFrame | None:
    path = (
        resolve_path(config, geometry_clusters_path)
        if geometry_clusters_path
        else configured_path(config, "processed_dir") / "geometry_clusters.csv"
    )
    if path.exists():
        return read_dataframe(path)
    return None


def _file_column(raw: pd.DataFrame) -> pd.Series:
    if "geometry" in raw.columns:
        return raw["geometry"].astype(str).map(lambda value: Path(value).name)
    return raw["geometry_path"].astype(str).map(lambda value: Path(value).name)


def _numeric(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[column], errors="coerce")


def _robust_norm(values: pd.Series) -> pd.Series:
    arr = pd.to_numeric(values, errors="coerce").fillna(0)
    finite = arr[np.isfinite(arr)]
    if finite.empty:
        return pd.Series(0.0, index=values.index)
    scale = float(np.percentile(finite, 95))
    if scale <= 0:
        return pd.Series(0.0, index=values.index)
    return (arr / scale).clip(lower=0)


def _tolerance(score: pd.Series, config: dict[str, Any]) -> pd.Series:
    dataset_cfg = config.get("dataset", {})
    abs_tol = float(dataset_cfg.get("standard_good_enough_abs_tol", 0.05))
    rel_tol = float(dataset_cfg.get("standard_good_enough_rel_tol", 0.01))
    return np.maximum(abs_tol, rel_tol * pd.to_numeric(score, errors="coerce").abs().fillna(0.0))
