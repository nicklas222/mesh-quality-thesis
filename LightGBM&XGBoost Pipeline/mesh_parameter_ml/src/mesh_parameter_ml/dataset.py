"""Build leakage-safe machine-learning datasets from scored runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import configured_path, resolve_path
from .gmsh_sweep import PARAMETER_COLUMNS, is_standard_parameters
from .io_utils import read_dataframe, write_dataframe


TARGET_COLUMNS = [
    "observed_best_score",
    "observed_worst_score",
    "standard_baseline_score",
    "score_range_per_file",
    "gap_to_observed_best",
    "relative_regret_to_best",
    "is_observed_best",
    "delta_vs_standard_baseline",
    "relative_lift_vs_standard_baseline",
    "is_better_than_standard",
    "standard_is_observed_best",
    "standard_is_good_enough",
    "has_improvement_opportunity",
]


def build_ml_dataset(
    scored_runs_path: str | Path,
    geometry_features_path: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
    geometry_clusters_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build the row-level ML dataset."""
    scored = read_dataframe(resolve_path(config, scored_runs_path))
    geometry = read_dataframe(resolve_path(config, geometry_features_path))
    if scored.empty:
        raise ValueError("scored_runs ist leer; Dataset kann nicht erzeugt werden.")
    if geometry.empty:
        raise ValueError("geometry_features ist leer; Dataset kann nicht erzeugt werden.")

    scored = scored.copy()
    scored["is_standard_candidate"] = scored.apply(lambda row: is_standard_parameters(row.to_dict(), config), axis=1)
    scored["mesh_score"] = pd.to_numeric(scored["mesh_score"], errors="coerce")

    file_stats = scored.groupby("file", dropna=False)["mesh_score"].agg(
        observed_best_score="max", observed_worst_score="min"
    )
    standard_scores = (
        scored.loc[scored["is_standard_candidate"]]
        .sort_values(["file", "mesh_score"], ascending=[True, False])
        .drop_duplicates("file")
        .set_index("file")["mesh_score"]
    )
    file_stats["standard_baseline_score"] = standard_scores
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
    df["is_better_than_standard"] = df["delta_vs_standard_baseline"] > _tolerance(
        df["observed_best_score"], config
    )

    baseline_gap = df["observed_best_score"] - df["standard_baseline_score"]
    tol = _tolerance(df["observed_best_score"], config)
    df["standard_is_observed_best"] = baseline_gap.abs() <= 1e-12
    df["standard_is_good_enough"] = baseline_gap <= tol
    df["has_improvement_opportunity"] = baseline_gap > tol

    geometry_cols = [column for column in geometry.columns if column not in {"file"}]
    df = df.merge(geometry[["file", *geometry_cols]], on="file", how="left", suffixes=("", "_geometry"))

    clusters = _load_clusters(config, geometry_clusters_path)
    if clusters is not None and not clusters.empty:
        df = df.merge(clusters, on="file", how="left")
    elif "geometry_cluster" not in df.columns:
        df["geometry_cluster"] = -1
        df["cluster_distance"] = np.nan

    df["split"] = assign_group_splits(df["file"], config)
    out = resolve_path(config, out_dir)
    write_dataframe(df, out / "ml_dataset.parquet")
    write_dataframe(df, out / "ml_dataset.csv")
    return df


def _load_clusters(config: dict[str, Any], geometry_clusters_path: str | Path | None) -> pd.DataFrame | None:
    path = resolve_path(config, geometry_clusters_path) if geometry_clusters_path else configured_path(config, "processed_dir") / "geometry_clusters.csv"
    if path.exists():
        return read_dataframe(path)
    return None


def _tolerance(score: pd.Series, config: dict[str, Any]) -> pd.Series:
    dataset_cfg = config.get("dataset", {})
    abs_tol = float(dataset_cfg.get("standard_good_enough_abs_tol", 0.05))
    rel_tol = float(dataset_cfg.get("standard_good_enough_rel_tol", 0.01))
    return np.maximum(abs_tol, rel_tol * pd.to_numeric(score, errors="coerce").abs().fillna(0.0))


def assign_group_splits(files: pd.Series, config: dict[str, Any]) -> pd.Series:
    """Assign train/val/test splits by file."""
    unique_files = pd.Series(files.astype(str).unique())
    rng = np.random.default_rng(int(config.get("random_seed", 42)))
    shuffled = unique_files.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).tolist()
    n = len(shuffled)
    train_ratio = float(config.get("split", {}).get("train_ratio", 0.70))
    val_ratio = float(config.get("split", {}).get("val_ratio", 0.15))
    train_end = int(round(n * train_ratio))
    val_end = train_end + int(round(n * val_ratio))
    mapping = {}
    for file_name in shuffled[:train_end]:
        mapping[file_name] = "train"
    for file_name in shuffled[train_end:val_end]:
        mapping[file_name] = "val"
    for file_name in shuffled[val_end:]:
        mapping[file_name] = "test"
    if n == 1:
        mapping[shuffled[0]] = "train"
    return files.astype(str).map(mapping).fillna("train")


def build_dataset_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Build dataset using configured paths."""
    return build_ml_dataset(
        configured_path(config, "processed_dir") / "scored_runs.parquet",
        configured_path(config, "processed_dir") / "geometry_features.parquet",
        configured_path(config, "processed_dir"),
        config,
    )
