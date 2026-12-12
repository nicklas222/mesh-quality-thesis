"""LightGBM mesher-parameter recommender for Dr.Q quality targets.

The script trains separate LightGBM regressors for real quality targets only:

    - min_quality
    - avg_quality

It intentionally does not create, train on, or rank by mesh_score. Failed mesh
runs without quality values are excluded from the quality regressions.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import warnings
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42
MIN_ROWS_FOR_MODEL = 20

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_INPUT_CSV = (
    SCRIPT_DIR
    / "Inkl. max-refinment"
    / "B6400-6545drq_step_feature_training_progress_current.csv"
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "lgbm_mesher_recommender_outputs"

DEFAULT_TARGETS = ["min_quality", "avg_quality"]
QUALITY_TARGETS = {"min_quality", "avg_quality"}
PARAMETER_COLUMNS = ["size_factor", "maximum_refinement", "refinement_angle_degrees"]

RESULT_COLUMNS = {
    "min_quality",
    "avg_quality",
    "mesh_score",
    "num_elements",
    "num_nodes",
    "runtime_seconds",
    "runtime_sec",
    "aspect_quality_min",
    "aspect_quality_mean",
    "failure_penalty",
    "runtime_cost_norm",
    "element_cost_norm",
    "node_cost_norm",
    "observed_best_score",
    "observed_worst_score",
    "standard_baseline_score",
    "score_range_per_file",
    "gap_to_observed_best",
    "relative_regret_to_best",
    "delta_vs_standard_baseline",
    "relative_lift_vs_standard_baseline",
    "rank_relevance",
}

META_COLUMNS = {
    "geometry",
    "geometry_path",
    "file",
    "file_path",
    "path",
    "filename",
    "name",
    "geometry_key",
    "geometry_type",
    "geometry_screening_status",
    "geometry_screening_reason",
    "target_quality",
    "automatic_refinement_status",
    "status",
    "error",
    "mesh_error",
    "run_id",
    "candidate_id",
    "split",
    "feature_status",
    "feature_backend",
    "feature_error",
    "feature_suggested_detection_mode_hint",
    "feature_suggestion_notes",
}

TARGET_FLAG_COLUMNS = {
    "drq_success",
    "mesh_success",
    "gmsh_success",
    "is_standard_candidate",
    "is_observed_best",
    "standard_is_observed_best",
    "standard_is_good_enough",
    "has_improvement_opportunity",
    "is_better_than_standard",
}

EXCLUDED_FEATURE_COLUMNS = RESULT_COLUMNS | META_COLUMNS | TARGET_FLAG_COLUMNS

OUTPUT_SUBDIRS = {
    "data_quality": "data_quality",
    "model_metrics": "model_metrics",
    "ranking_metrics": "ranking_metrics",
    "recommendations": "recommendations",
    "plots": "plots",
    "regression_plots": "plots/regression",
    "importance_plots": "plots/feature_importance",
    "shap_plots": "plots/shap",
    "pdp_plots": "plots/partial_dependence",
    "sensitivity_plots": "plots/parameter_sensitivity",
    "explainability": "explainability",
    "error_analysis": "error_analysis",
    "feature_ablation": "feature_ablation",
    "round_pruning": "feature_ablation/round_based_pruning",
    "reports": "reports",
}

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)


@dataclass(frozen=True)
class RunConfig:
    input_csv: Path
    output_dir: Path
    targets: list[str]
    ranking_primary_target: str
    ranking_secondary_target: str
    near_optimal_tolerance: float
    estimators: int
    learning_rate: float
    num_leaves: int
    no_shap: bool
    no_plots: bool
    no_feature_ablation: bool
    feature_ablation_estimators: int
    no_round_pruning: bool
    round_pruning_estimators: int
    round_pruning_min_cad_features: int
    round_pruning_max_rounds: int
    apply_round_pruned_features: bool
    auto_colab_download: bool
    top_k: list[int]


@dataclass
class FoldArtifacts:
    regression_predictions: dict[str, pd.DataFrame]
    ranking_candidates: dict[str, pd.DataFrame]
    ranking_per_geometry: dict[str, pd.DataFrame]
    ranking_metrics_by_fold: pd.DataFrame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LightGBM quality models and rank Dr.Q mesher parameters."
    )
    parser.add_argument("--input-csv", default=str(DEFAULT_INPUT_CSV))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--targets", default="min_quality,avg_quality")
    parser.add_argument("--ranking-primary-target", default="min_quality")
    parser.add_argument("--ranking-secondary-target", default="avg_quality")
    parser.add_argument("--near-optimal-tolerance", type=float, default=0.02)
    parser.add_argument("--estimators", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--no-shap", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--no-feature-ablation",
        action="store_true",
        help="Skip individual CAD feature ablation analysis.",
    )
    parser.add_argument(
        "--feature-ablation-estimators",
        type=int,
        default=120,
        help="Number of LightGBM trees used for the slower individual CAD feature ablation.",
    )
    parser.add_argument(
        "--no-round-pruning",
        action="store_true",
        help="Skip round-based recursive CAD feature pruning.",
    )
    parser.add_argument(
        "--round-pruning-estimators",
        type=int,
        default=120,
        help="Number of LightGBM trees used during round-based feature pruning.",
    )
    parser.add_argument(
        "--round-pruning-min-cad-features",
        type=int,
        default=0,
        help="Stop pruning when this many CAD feature_* columns remain. Parameter columns are never pruned.",
    )
    parser.add_argument(
        "--round-pruning-max-rounds",
        type=int,
        default=0,
        help="Maximum number of pruning rounds. Use 0 to continue until the minimum CAD feature count is reached.",
    )
    parser.add_argument(
        "--apply-round-pruned-features",
        action="store_true",
        help="Use the best round-based pruning feature set for final CV, interpretability, and recommendations.",
    )
    parser.add_argument(
        "--no-colab-download",
        action="store_true",
        help="Do not automatically download the final ZIP when running in Google Colab.",
    )
    parser.add_argument("--top-k", default="1,3,5,10")
    args, _unknown = parser.parse_known_args()
    return args


def parse_csv_list(value: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("Expected at least one comma-separated value.")
    return items


def parse_top_k(value: str) -> list[int]:
    top_k = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not top_k or min(top_k) < 1:
        raise ValueError("--top-k must contain positive integers.")
    return top_k


def resolve_input_csv(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    if path.exists():
        return path.resolve()

    try:
        from google.colab import files as colab_files  # type: ignore[import-not-found]
    except Exception as exc:
        raise FileNotFoundError(
            f"Input CSV not found: {path}. Pass --input-csv with the merged training CSV."
        ) from exc

    print("Upload the merged Dr.Q/STEP training CSV.")
    uploaded = colab_files.upload()
    csv_files = [name for name in uploaded.keys() if name.lower().endswith(".csv")]
    if not csv_files:
        raise ValueError("No CSV file uploaded.")
    if len(csv_files) > 1:
        print("Multiple CSVs uploaded. Using:", csv_files[0])
    return Path(csv_files[0]).resolve()


def build_config(args: argparse.Namespace) -> RunConfig:
    targets = parse_csv_list(args.targets)
    invalid_targets = sorted(set(targets) - QUALITY_TARGETS)
    if invalid_targets:
        raise ValueError(
            "Only real quality targets are allowed. Invalid: "
            + ", ".join(invalid_targets)
        )
    if args.ranking_primary_target not in targets:
        raise ValueError("--ranking-primary-target must be one of --targets.")
    if args.ranking_secondary_target not in targets:
        raise ValueError("--ranking-secondary-target must be one of --targets.")
    if args.ranking_primary_target == args.ranking_secondary_target and len(targets) > 1:
        raise ValueError("Primary and secondary ranking targets should differ.")

    return RunConfig(
        input_csv=resolve_input_csv(args.input_csv),
        output_dir=Path(args.output_dir).resolve(),
        targets=targets,
        ranking_primary_target=args.ranking_primary_target,
        ranking_secondary_target=args.ranking_secondary_target,
        near_optimal_tolerance=float(args.near_optimal_tolerance),
        estimators=int(args.estimators),
        learning_rate=float(args.learning_rate),
        num_leaves=int(args.num_leaves),
        no_shap=bool(args.no_shap),
        no_plots=bool(args.no_plots),
        no_feature_ablation=bool(args.no_feature_ablation),
        feature_ablation_estimators=max(1, int(args.feature_ablation_estimators)),
        no_round_pruning=bool(args.no_round_pruning),
        round_pruning_estimators=max(1, int(args.round_pruning_estimators)),
        round_pruning_min_cad_features=max(0, int(args.round_pruning_min_cad_features)),
        round_pruning_max_rounds=max(0, int(args.round_pruning_max_rounds)),
        apply_round_pruned_features=bool(args.apply_round_pruned_features),
        auto_colab_download=not bool(args.no_colab_download),
        top_k=parse_top_k(args.top_k),
    )


def make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {key: output_dir / rel for key, rel in OUTPUT_SUBDIRS.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def basename_clean(value: Any) -> str:
    if pd.isna(value):
        return ""
    return os.path.basename(str(value).strip().replace("\\", "/")).lower()


def coerce_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col in META_COLUMNS:
            continue
        if out[col].dtype == object:
            converted = pd.to_numeric(out[col], errors="coerce")
            if converted.notna().sum() > 0:
                out[col] = converted
    return out


def ensure_geometry_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "geometry_key" in out.columns:
        out["geometry_key"] = out["geometry_key"].map(basename_clean)
        return out
    for candidate in ["file", "geometry", "filename", "name", "geometry_path", "file_path"]:
        if candidate in out.columns:
            out["geometry_key"] = out[candidate].map(basename_clean)
            return out
    raise ValueError("CSV needs geometry_key, file, geometry, or a path-like geometry column.")


def load_training_csv(config: RunConfig) -> pd.DataFrame:
    df = pd.read_csv(config.input_csv)
    df = coerce_numeric_columns(df)
    df = ensure_geometry_key(df)
    if "status" in df.columns:
        df["status"] = df["status"].astype(str).str.strip().str.lower()
    else:
        df["status"] = "unknown"

    for target in config.targets:
        if target not in df.columns:
            raise ValueError(f"Target column missing: {target}")
        df[target] = pd.to_numeric(df[target], errors="coerce")

    for col in PARAMETER_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Use only mesher parameter columns and numeric feature_* columns."""
    features: list[str] = []
    min_valid_values = max(20, int(0.05 * len(df)))

    for col in PARAMETER_COLUMNS:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().sum() >= min_valid_values and values.nunique(dropna=True) > 1:
            features.append(col)

    for col in df.columns:
        if not col.startswith("feature_"):
            continue
        if col in EXCLUDED_FEATURE_COLUMNS:
            continue
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if values.notna().sum() < min_valid_values:
            continue
        if values.nunique(dropna=True) <= 1:
            continue
        features.append(col)

    return list(dict.fromkeys(features))


def available_parameter_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in PARAMETER_COLUMNS if col in df.columns and df[col].notna().any()]


def make_lgbm_model(config: RunConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                lgb.LGBMRegressor(
                    objective="regression",
                    n_estimators=config.estimators,
                    learning_rate=config.learning_rate,
                    num_leaves=config.num_leaves,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbosity=-1,
                ),
            ),
        ]
    )


def regression_metric_row(
    target: str,
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    fold: int | str = "overall",
) -> dict[str, Any]:
    true = pd.Series(y_true, dtype="float64")
    pred = pd.Series(y_pred, dtype="float64")
    mask = true.notna() & pred.notna()
    true = true[mask]
    pred = pred[mask]
    residual = pred - true
    return {
        "target": target,
        "fold": fold,
        "rows": int(len(true)),
        "mae": float(mean_absolute_error(true, pred)),
        "rmse": float(mean_squared_error(true, pred) ** 0.5),
        "r2": float(r2_score(true, pred)) if len(true) > 1 else np.nan,
        "spearman_corr": float(true.corr(pred, method="spearman")) if len(true) > 1 else np.nan,
        "pearson_corr": float(true.corr(pred, method="pearson")) if len(true) > 1 else np.nan,
        "median_absolute_error": float(residual.abs().median()),
        "target_mean": float(true.mean()),
        "target_std": float(true.std()),
    }


def prepare_quality_training_data(df: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    training = df.copy()
    if "size_factor" in training.columns:
        training = training[training["size_factor"].notna()].copy()
    if "status" in training.columns:
        training = training[training["status"].eq("ok")].copy()
    training = training.dropna(subset=["geometry_key", *targets]).copy()
    if len(training) < MIN_ROWS_FOR_MODEL:
        raise ValueError(f"Too few quality training rows: {len(training)}")
    return training


def strategy_definitions(primary: str, secondary: str) -> dict[str, list[str]]:
    other_primary = secondary
    other_secondary = primary
    strategies = {
        "configured_primary_secondary": [primary, secondary],
        "swapped_primary_secondary": [other_primary, other_secondary],
        "min_quality_only": ["min_quality"],
        "avg_quality_only": ["avg_quality"],
    }
    return {name: cols for name, cols in strategies.items() if all(col in QUALITY_TARGETS for col in cols)}


def prediction_column(target: str) -> str:
    return f"predicted_{target}"


def actual_column(target: str) -> str:
    return f"actual_{target}"


def make_observed_candidate_rows(
    df: pd.DataFrame,
    param_cols: list[str],
    feature_cols: list[str],
) -> pd.DataFrame:
    feature_keep = [col for col in feature_cols if col in df.columns and col not in param_cols]
    keep = ["geometry_key", *param_cols, *feature_keep, "min_quality", "avg_quality"]
    optional = [col for col in ["geometry", "file"] if col in df.columns]
    keep = optional + keep
    observed = df[keep].copy()
    observed = observed.rename(
        columns={
            "min_quality": "actual_min_quality",
            "avg_quality": "actual_avg_quality",
        }
    )
    return observed


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "No rows."
    view = df.head(max_rows).copy() if max_rows else df.copy()
    try:
        return view.to_markdown(index=False)
    except Exception:
        return "```text\n" + view.to_string(index=False) + "\n```"


def actual_sort_candidates(df: pd.DataFrame, primary: str, secondary: str | None) -> pd.DataFrame:
    sort_cols = [actual_column(primary)]
    ascending = [False]
    if secondary:
        sort_cols.append(actual_column(secondary))
        ascending.append(False)
    return df.sort_values(sort_cols, ascending=ascending, kind="mergesort").copy()


def predicted_sort_candidates(df: pd.DataFrame, strategy_targets: list[str]) -> pd.DataFrame:
    sort_cols = [prediction_column(target) for target in strategy_targets]
    return df.sort_values(sort_cols, ascending=[False] * len(sort_cols), kind="mergesort").copy()


def annotate_actual_ranks(
    candidates: pd.DataFrame,
    primary: str,
    secondary: str | None,
) -> pd.DataFrame:
    rows = []
    for _, group in candidates.groupby("geometry_key", sort=False):
        ranked = actual_sort_candidates(group, primary, secondary)
        ranked["actual_rank_primary"] = np.arange(1, len(ranked) + 1)
        ranked["is_actual_best_primary"] = ranked["actual_rank_primary"].eq(1)

        if secondary:
            sec_ranked = actual_sort_candidates(group, secondary, primary)
            sec_best_index = sec_ranked.index[:1]
            ranked["is_actual_best_secondary"] = ranked.index.isin(sec_best_index)
        else:
            ranked["is_actual_best_secondary"] = False
        rows.append(ranked)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def evaluate_strategy_candidates(
    candidates: pd.DataFrame,
    strategy_name: str,
    strategy_targets: list[str],
    primary_actual: str,
    secondary_actual: str | None,
    top_k: list[int],
    near_optimal_tolerance: float,
    fold: int | str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    annotated = annotate_actual_ranks(candidates, primary_actual, secondary_actual)
    if annotated.empty:
        return pd.DataFrame(), pd.DataFrame()

    all_rows = []
    per_geometry_rows = []

    for geometry_key, group in annotated.groupby("geometry_key", sort=False):
        predicted = predicted_sort_candidates(group, strategy_targets).copy()
        predicted["rank_predicted"] = np.arange(1, len(predicted) + 1)

        actual_best = group.loc[group["actual_rank_primary"].idxmin()]
        top1 = predicted.iloc[0]
        top1_actual_rank = int(top1["actual_rank_primary"])
        reciprocal_rank = 1.0 / float(top1_actual_rank)
        best_primary_value = float(actual_best[actual_column(primary_actual)])
        top1_primary_value = float(top1[actual_column(primary_actual)])
        best_min = float(group["actual_min_quality"].max())
        best_avg = float(group["actual_avg_quality"].max())
        top1_min = float(top1["actual_min_quality"])
        top1_avg = float(top1["actual_avg_quality"])

        for k in top_k:
            hit_col = f"is_primary_best_in_top_{k}"
            near_col = f"is_near_optimal_primary_in_top_{k}"
            top_k_df = predicted.head(min(k, len(predicted)))
            predicted[hit_col] = bool(top_k_df["is_actual_best_primary"].any())
            predicted[near_col] = bool(
                (top_k_df[actual_column(primary_actual)] >= best_primary_value - near_optimal_tolerance).any()
            )

        predicted["fold"] = fold
        predicted["ranking_strategy"] = strategy_name
        all_rows.append(predicted)

        per_row: dict[str, Any] = {
            "fold": fold,
            "ranking_strategy": strategy_name,
            "geometry_key": geometry_key,
            "n_candidates": int(len(predicted)),
            "actual_rank_of_predicted_top1": top1_actual_rank,
            "reciprocal_rank": reciprocal_rank,
            "actual_min_quality_regret_top1": best_min - top1_min,
            "actual_avg_quality_regret_top1": best_avg - top1_avg,
            "actual_primary_regret_top1": best_primary_value - top1_primary_value,
        }
        for col in PARAMETER_COLUMNS:
            if col in top1.index:
                per_row[f"predicted_top1_{col}"] = top1[col]
            if col in actual_best.index:
                per_row[f"actual_best_{col}"] = actual_best[col]
        for target in QUALITY_TARGETS:
            per_row[f"predicted_top1_predicted_{target}"] = top1.get(prediction_column(target), np.nan)
            per_row[f"predicted_top1_actual_{target}"] = top1.get(actual_column(target), np.nan)
            per_row[f"best_actual_{target}"] = group[actual_column(target)].max()
        for k in top_k:
            top_k_df = predicted.head(min(k, len(predicted)))
            per_row[f"top_{k}_hit"] = bool(top_k_df["is_actual_best_primary"].any())
            per_row[f"near_optimal_top_{k}_hit"] = bool(
                (top_k_df[actual_column(primary_actual)] >= best_primary_value - near_optimal_tolerance).any()
            )
        per_geometry_rows.append(per_row)

    all_candidates = pd.concat(all_rows, ignore_index=True)
    per_geometry = pd.DataFrame(per_geometry_rows)
    return all_candidates, per_geometry


def summarize_ranking_metrics(per_geometry: pd.DataFrame, top_k: list[int]) -> pd.DataFrame:
    if per_geometry.empty:
        return pd.DataFrame()
    group_cols = ["ranking_strategy"]
    if "fold" in per_geometry.columns:
        group_cols = ["ranking_strategy", "fold"]

    rows = []
    for keys, group in per_geometry.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        row["geometries"] = int(group["geometry_key"].nunique())
        for k in top_k:
            row[f"top_{k}_hit_rate"] = float(group[f"top_{k}_hit"].mean())
            row[f"near_optimal_top_{k}_rate"] = float(group[f"near_optimal_top_{k}_hit"].mean())
        row["mrr"] = float(group["reciprocal_rank"].mean())
        row["mean_actual_rank_of_predicted_top1"] = float(group["actual_rank_of_predicted_top1"].mean())
        row["mean_min_quality_regret"] = float(group["actual_min_quality_regret_top1"].mean())
        row["median_min_quality_regret"] = float(group["actual_min_quality_regret_top1"].median())
        row["mean_avg_quality_regret"] = float(group["actual_avg_quality_regret_top1"].mean())
        row["median_avg_quality_regret"] = float(group["actual_avg_quality_regret_top1"].median())
        row["mean_primary_regret"] = float(group["actual_primary_regret_top1"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_ranking_summary(per_geometry: pd.DataFrame, top_k: list[int]) -> pd.DataFrame:
    if per_geometry.empty:
        return pd.DataFrame()
    rows = []
    for strategy, group in per_geometry.groupby("ranking_strategy"):
        row: dict[str, Any] = {"ranking_strategy": strategy, "geometries": int(group["geometry_key"].nunique())}
        for k in top_k:
            row[f"top_{k}_hit_rate"] = float(group[f"top_{k}_hit"].mean())
            row[f"near_optimal_top_{k}_rate"] = float(group[f"near_optimal_top_{k}_hit"].mean())
        row["mrr"] = float(group["reciprocal_rank"].mean())
        row["mean_actual_rank_of_predicted_top1"] = float(group["actual_rank_of_predicted_top1"].mean())
        row["mean_min_quality_regret"] = float(group["actual_min_quality_regret_top1"].mean())
        row["median_min_quality_regret"] = float(group["actual_min_quality_regret_top1"].median())
        row["mean_avg_quality_regret"] = float(group["actual_avg_quality_regret_top1"].mean())
        row["median_avg_quality_regret"] = float(group["actual_avg_quality_regret_top1"].median())
        row["mean_primary_regret"] = float(group["actual_primary_regret_top1"].mean())
        rows.append(row)
    result = pd.DataFrame(rows)
    sort_col = f"top_{max([k for k in top_k if k <= 5] or top_k)}_hit_rate"
    return result.sort_values([sort_col, "mrr", "mean_primary_regret"], ascending=[False, False, True])


def cad_feature_group(feature: str) -> str:
    """Map one STEP/CAD feature column to an interpretable feature family."""
    if not feature.startswith("feature_"):
        return "non_cad_parameter"
    name = feature.removeprefix("feature_")
    if name == "file_size_bytes":
        return "file_size"
    if name.startswith("bbox_"):
        return "bbox_size_shape"
    if name in {"solid_count", "shell_count", "face_count", "edge_count", "vertex_count"}:
        return "topology_counts"
    if (
        name.startswith("edge_length_")
        or name.startswith("effective_edge_length_")
        or name.startswith("degenerate_edge_")
        or name == "geometry_noise_floor"
    ):
        return "edge_lengths"
    if name.startswith("face_area_") or name.startswith("effective_face_area_"):
        return "face_areas"
    if name.startswith("face_aspect_proxy_"):
        return "face_aspect"
    if name.startswith("circle_radius_") or name.startswith("cylinder_radius_"):
        return "radii"
    if (
        name.startswith("small_feature_")
        or name.startswith("small_edge_")
        or name.startswith("small_face_")
    ):
        return "small_features"
    if (
        name.startswith("curved_entity_")
        or name.startswith("freecad_curve_")
        or name.startswith("freecad_surface_")
    ):
        return "curvature_and_type_counts"
    if name in {"surface_area", "volume"}:
        return "surface_volume"
    if name.startswith("suggested_"):
        return "parameter_hints"
    return "other_cad_features"


def cad_feature_items(feature_cols: list[str]) -> list[dict[str, str]]:
    """Return one ablation item per individual STEP/CAD feature column."""
    items = []
    for col in feature_cols:
        if col in PARAMETER_COLUMNS or not col.startswith("feature_"):
            continue
        items.append(
            {
                "feature": col,
                "feature_family": cad_feature_group(col),
                "display_feature": col.removeprefix("feature_"),
            }
        )
    return sorted(items, key=lambda item: (item["feature_family"], item["feature"]))


def overall_regression_metrics_from_artifacts(artifacts: FoldArtifacts) -> pd.DataFrame:
    rows = []
    for target, pred in artifacts.regression_predictions.items():
        if pred.empty:
            continue
        rows.append(regression_metric_row(target, pred[target], pred["prediction"], fold="overall"))
    return pd.DataFrame(rows)


def default_strategy_row(ranking_summary: pd.DataFrame) -> dict[str, float]:
    if ranking_summary.empty or "ranking_strategy" not in ranking_summary.columns:
        return {}
    row_df = ranking_summary[ranking_summary["ranking_strategy"].eq("configured_primary_secondary")]
    if row_df.empty:
        row_df = ranking_summary.head(1)
    row = row_df.iloc[0]
    keys = [
        "top_1_hit_rate",
        "near_optimal_top_1_rate",
        "top_3_hit_rate",
        "near_optimal_top_3_rate",
        "top_5_hit_rate",
        "near_optimal_top_5_rate",
        "mrr",
        "mean_primary_regret",
    ]
    return {key: float(row[key]) for key in keys if key in row and pd.notna(row[key])}


def plot_feature_ablation_by_target(ablation_by_target: pd.DataFrame, output_path: Path) -> None:
    if ablation_by_target.empty:
        return
    plot_df = ablation_by_target.copy()
    plot_df["r2_loss"] = pd.to_numeric(plot_df["r2_loss"], errors="coerce")
    plot_df["display_feature"] = plot_df["feature"].astype(str).str.replace("^feature_", "", regex=True)
    order = (
        plot_df.groupby("feature")["r2_loss"]
        .max()
        .sort_values(ascending=True)
        .head(50)
        .index.tolist()
    )
    targets = plot_df["target"].dropna().unique().tolist()
    y = np.arange(len(order))
    height = 0.8 / max(len(targets), 1)

    plt.figure(figsize=(11, max(5, 0.45 * len(order))))
    for idx, target in enumerate(targets):
        sub = plot_df[plot_df["target"].eq(target)].set_index("feature")
        values = [float(sub.loc[feature, "r2_loss"]) if feature in sub.index else np.nan for feature in order]
        offset = (idx - (len(targets) - 1) / 2.0) * height
        plt.barh(y + offset, values, height=height, label=target)

    labels = [
        plot_df.loc[plot_df["feature"].eq(feature), "display_feature"].iloc[0]
        if plot_df["feature"].eq(feature).any()
        else feature
        for feature in order
    ]
    plt.axvline(0.0, color="black", linewidth=1)
    plt.yticks(y, labels)
    plt.xlabel("R2 loss when feature is removed (negative means removal improved CV R2)")
    title_suffix = "top 50 safest shown" if len(plot_df["feature"].unique()) > len(order) else "all features"
    plt.title(f"Individual CAD feature ablation ({title_suffix})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_feature_ablation_ranking(ranking: pd.DataFrame, output_path: Path) -> None:
    if ranking.empty:
        return
    plot_df = ranking.sort_values("removal_risk_score", ascending=True).head(50).copy()
    plot_df["display_feature"] = plot_df["feature"].astype(str).str.replace("^feature_", "", regex=True)
    plt.figure(figsize=(11, max(5, 0.45 * len(plot_df))))
    colors = np.where(plot_df["removal_risk_score"] <= 0.01, "#2ca02c", "#ff7f0e")
    plt.barh(plot_df["display_feature"], plot_df["removal_risk_score"], color=colors)
    plt.xlabel("Removal risk score (lower = safer to remove)")
    title_suffix = "top 50 safest shown" if len(ranking) > len(plot_df) else "all features"
    plt.title(f"Individual CAD features ranked by quality loss ({title_suffix})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def finite_mean(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(numeric.mean()) if not numeric.empty else np.nan


def concat_nonempty_frames(frames: Any) -> pd.DataFrame:
    nonempty = [df for df in frames if isinstance(df, pd.DataFrame) and not df.empty]
    return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()


def summarize_pruning_quality(regression_metrics: pd.DataFrame, ranking_summary: pd.DataFrame) -> dict[str, float]:
    summary: dict[str, float] = {
        "mean_mae": finite_mean(regression_metrics["mae"]) if "mae" in regression_metrics else np.nan,
        "mean_rmse": finite_mean(regression_metrics["rmse"]) if "rmse" in regression_metrics else np.nan,
        "mean_r2": finite_mean(regression_metrics["r2"]) if "r2" in regression_metrics else np.nan,
        "mean_spearman_corr": finite_mean(regression_metrics["spearman_corr"]) if "spearman_corr" in regression_metrics else np.nan,
        "mean_pearson_corr": finite_mean(regression_metrics["pearson_corr"]) if "pearson_corr" in regression_metrics else np.nan,
    }
    for _, row in regression_metrics.iterrows():
        target = str(row.get("target", "")).strip()
        if not target:
            continue
        for metric in ["mae", "rmse", "r2", "spearman_corr", "pearson_corr"]:
            summary[f"{target}_{metric}"] = float(row.get(metric, np.nan))

    for key, value in default_strategy_row(ranking_summary).items():
        summary[f"ranking_{key}"] = float(value)
    return summary


def evaluate_pruning_state(
    training: pd.DataFrame,
    feature_cols: list[str],
    config: RunConfig,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    artifacts = run_groupkfold_models_and_rankings(training, feature_cols, config)
    regression_metrics = overall_regression_metrics_from_artifacts(artifacts)
    ranking_per_geometry = concat_nonempty_frames(artifacts.ranking_per_geometry.values())
    ranking_summary = aggregate_ranking_summary(ranking_per_geometry, config.top_k)
    quality_summary = summarize_pruning_quality(regression_metrics, ranking_summary)
    return quality_summary, regression_metrics, ranking_summary


def combined_lightgbm_feature_relevance(
    training: pd.DataFrame,
    feature_cols: list[str],
    config: RunConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = fit_final_models(training, feature_cols, config)
    detail_rows = []
    for target, model in models.items():
        gain, split = feature_importance_tables(model, feature_cols)
        split_by_feature = split.set_index("feature")["importance"].to_dict()
        total_gain = float(pd.to_numeric(gain["importance"], errors="coerce").sum())
        for _, row in gain.iterrows():
            feature = str(row["feature"])
            gain_value = float(row.get("importance", 0.0))
            split_value = float(split_by_feature.get(feature, 0.0))
            detail_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "feature_family": cad_feature_group(feature),
                    "display_feature": feature.removeprefix("feature_"),
                    "gain_importance": gain_value,
                    "split_importance": split_value,
                    "normalized_gain_importance": gain_value / total_gain if total_gain > 0 else 0.0,
                }
            )

    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        return pd.DataFrame(), detail

    combined = (
        detail.groupby(["feature", "feature_family", "display_feature"], as_index=False)
        .agg(
            gain_importance_sum=("gain_importance", "sum"),
            gain_importance_mean=("gain_importance", "mean"),
            split_importance_sum=("split_importance", "sum"),
            split_importance_mean=("split_importance", "mean"),
            normalized_gain_importance_mean=("normalized_gain_importance", "mean"),
            normalized_gain_importance_max=("normalized_gain_importance", "max"),
        )
        .sort_values(
            [
                "normalized_gain_importance_mean",
                "gain_importance_sum",
                "split_importance_sum",
                "feature",
            ],
            ascending=[True, True, True, True],
        )
    )
    return combined, detail


def pruning_quality_row(
    round_idx: int,
    removed_features_count: int,
    removed_feature: str,
    remaining_features: list[str],
    quality_summary: dict[str, float],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "round": round_idx,
        "removed_features_count": removed_features_count,
        "removed_feature": removed_feature,
        "remaining_features": len(remaining_features),
        "remaining_cad_features": len([col for col in remaining_features if col.startswith("feature_")]),
        "remaining_features_json": json.dumps(remaining_features),
    }
    row.update(quality_summary)
    return row


def add_round_columns(df: pd.DataFrame, round_idx: int, removed_features_count: int, removed_feature: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out.insert(0, "removed_feature", removed_feature)
    out.insert(0, "removed_features_count", removed_features_count)
    out.insert(0, "round", round_idx)
    return out


def quality_delta_columns(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    keys = [
        "mean_mae",
        "mean_rmse",
        "mean_r2",
        "mean_spearman_corr",
        "ranking_top_1_hit_rate",
        "ranking_near_optimal_top_1_rate",
        "ranking_top_3_hit_rate",
        "ranking_mean_primary_regret",
    ]
    out: dict[str, float] = {}
    for key in keys:
        before_value = before.get(key, np.nan)
        after_value = after.get(key, np.nan)
        out[f"{key}_before"] = before_value
        out[f"{key}_after"] = after_value
        out[f"{key}_delta"] = (
            after_value - before_value
            if np.isfinite(before_value) and np.isfinite(after_value)
            else np.nan
        )
    return out


def plot_round_pruning_quality(quality_by_round: pd.DataFrame, output_path: Path, targets: list[str]) -> None:
    if quality_by_round.empty or "removed_features_count" not in quality_by_round:
        return
    plot_df = quality_by_round.copy()
    x = pd.to_numeric(plot_df["removed_features_count"], errors="coerce")

    plt.figure(figsize=(10, 6))
    if "mean_r2" in plot_df:
        plt.plot(x, pd.to_numeric(plot_df["mean_r2"], errors="coerce"), marker="o", linewidth=2.2, label="mean R2")
    for target in targets:
        col = f"{target}_r2"
        if col in plot_df:
            plt.plot(x, pd.to_numeric(plot_df[col], errors="coerce"), marker="o", linewidth=1.4, label=f"{target} R2")
    plt.xlabel("Removed CAD features")
    plt.ylabel("Cross-validated R2 (higher is better)")
    plt.title("Round-based feature pruning: quality vs removed features")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_round_pruning_removed_relevance(removed_features: pd.DataFrame, output_path: Path) -> None:
    if removed_features.empty:
        return
    plot_df = removed_features.head(50).copy()
    plot_df["label"] = (
        plot_df["round"].astype(str)
        + ". "
        + plot_df["display_feature"].astype(str)
    )
    plot_df = plot_df.iloc[::-1]
    plt.figure(figsize=(11, max(5, 0.45 * len(plot_df))))
    plt.barh(
        plot_df["label"],
        pd.to_numeric(plot_df["normalized_gain_importance_mean"], errors="coerce"),
        color="#4C78A8",
    )
    plt.xlabel("Mean normalized LightGBM gain at removal time")
    title_suffix = "first 50 removals shown" if len(removed_features) > len(plot_df) else "all removals"
    plt.title(f"Removed feature relevance ({title_suffix})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def plot_round_pruning_dashboard(
    quality_by_round: pd.DataFrame,
    removed_features: pd.DataFrame,
    output_path: Path,
    targets: list[str],
) -> None:
    if quality_by_round.empty and removed_features.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_quality, ax_error, ax_removed, ax_remaining = axes.ravel()

    if not quality_by_round.empty:
        plot_df = quality_by_round.copy()
        x = pd.to_numeric(plot_df.get("removed_features_count"), errors="coerce")

        if "mean_r2" in plot_df:
            ax_quality.plot(x, pd.to_numeric(plot_df["mean_r2"], errors="coerce"), marker="o", linewidth=2.2, label="mean R2")
        for target in targets:
            col = f"{target}_r2"
            if col in plot_df:
                ax_quality.plot(x, pd.to_numeric(plot_df[col], errors="coerce"), marker="o", linewidth=1.4, label=f"{target} R2")
        ax_quality.set_title("Quality during pruning")
        ax_quality.set_xlabel("Removed CAD features")
        ax_quality.set_ylabel("R2, higher is better")
        ax_quality.grid(alpha=0.25)
        ax_quality.legend(fontsize=8)

        for col, label in [("mean_rmse", "mean RMSE"), ("mean_mae", "mean MAE")]:
            if col in plot_df:
                ax_error.plot(x, pd.to_numeric(plot_df[col], errors="coerce"), marker="o", linewidth=1.8, label=label)
        ax_error.set_title("Error during pruning")
        ax_error.set_xlabel("Removed CAD features")
        ax_error.set_ylabel("Error, lower is better")
        ax_error.grid(alpha=0.25)
        ax_error.legend(fontsize=8)

        if "remaining_cad_features" in plot_df:
            ax_remaining.plot(
                pd.to_numeric(plot_df["round"], errors="coerce"),
                pd.to_numeric(plot_df["remaining_cad_features"], errors="coerce"),
                marker="o",
                linewidth=2.0,
                color="#4C78A8",
            )
        ax_remaining.set_title("Remaining CAD features")
        ax_remaining.set_xlabel("Pruning round")
        ax_remaining.set_ylabel("CAD feature count")
        ax_remaining.grid(alpha=0.25)
    else:
        for ax in [ax_quality, ax_error, ax_remaining]:
            ax.axis("off")

    if not removed_features.empty:
        removed_df = removed_features.head(20).copy().iloc[::-1]
        labels = (
            removed_df["round"].astype(str)
            + ". "
            + removed_df["display_feature"].astype(str)
        )
        ax_removed.barh(
            labels,
            pd.to_numeric(removed_df["normalized_gain_importance_mean"], errors="coerce"),
            color="#59A14F",
        )
        ax_removed.set_title("Removed features, first 20")
        ax_removed.set_xlabel("Mean normalized gain at removal")
    else:
        ax_removed.axis("off")

    fig.suptitle("Round-Based Feature Pruning Dashboard", fontsize=15)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def best_pruning_feature_set(quality_by_round: pd.DataFrame, fallback_features: list[str]) -> tuple[list[str], dict[str, Any]]:
    if quality_by_round.empty or "remaining_features_json" not in quality_by_round:
        return fallback_features, {}

    work = quality_by_round.copy()
    work["_quality_sort"] = pd.to_numeric(work.get("mean_r2"), errors="coerce").fillna(-np.inf)
    work["_removed_sort"] = pd.to_numeric(work.get("removed_features_count"), errors="coerce").fillna(0)
    best = work.sort_values(["_quality_sort", "_removed_sort"], ascending=[False, False]).iloc[0]
    try:
        features = json.loads(str(best["remaining_features_json"]))
    except json.JSONDecodeError:
        features = fallback_features
    if not isinstance(features, list) or not features:
        features = fallback_features
    return [str(feature) for feature in features], best.drop(labels=["_quality_sort", "_removed_sort"]).to_dict()


def save_round_based_feature_pruning_outputs(
    training: pd.DataFrame,
    feature_cols: list[str],
    config: RunConfig,
    dirs: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Recursively remove the currently least relevant CAD feature and track CV quality."""
    out_dir = dirs["round_pruning"]
    out_dir.mkdir(parents=True, exist_ok=True)

    cad_features = [col for col in feature_cols if col.startswith("feature_")]
    pd.DataFrame(
        {
            "feature": feature_cols,
            "prunable_by_round_pruning": [feature in cad_features for feature in feature_cols],
        }
    ).to_csv(out_dir / "round_based_pruning_feature_inventory.csv", index=False)

    if not cad_features:
        return pd.DataFrame(), pd.DataFrame(), feature_cols

    pruning_config = replace(
        config,
        estimators=min(config.estimators, config.round_pruning_estimators),
    )
    min_cad_features = max(0, config.round_pruning_min_cad_features)

    print(
        "Round-based feature pruning baseline: "
        f"{len(feature_cols)} features, {len(cad_features)} prunable CAD features, "
        f"{pruning_config.estimators} estimators"
    )

    current_features = list(feature_cols)
    quality_rows: list[dict[str, Any]] = []
    removed_rows: list[dict[str, Any]] = []
    regression_metric_frames: list[pd.DataFrame] = []
    ranking_metric_frames: list[pd.DataFrame] = []
    relevance_detail_frames: list[pd.DataFrame] = []

    current_quality, current_regression, current_ranking = evaluate_pruning_state(
        training,
        current_features,
        pruning_config,
    )
    quality_rows.append(pruning_quality_row(0, 0, "", current_features, current_quality))
    regression_metric_frames.append(add_round_columns(current_regression, 0, 0, ""))
    ranking_metric_frames.append(add_round_columns(current_ranking, 0, 0, ""))

    round_idx = 0
    while True:
        removable = [col for col in current_features if col.startswith("feature_")]
        if len(removable) <= min_cad_features:
            break
        if len(current_features) <= 1:
            break
        if config.round_pruning_max_rounds and round_idx >= config.round_pruning_max_rounds:
            break

        combined_relevance, relevance_detail = combined_lightgbm_feature_relevance(
            training,
            current_features,
            pruning_config,
        )
        if combined_relevance.empty:
            break

        next_round = round_idx + 1
        relevance_detail_frames.append(add_round_columns(relevance_detail, next_round, next_round, ""))
        removable_relevance = combined_relevance[combined_relevance["feature"].isin(removable)].copy()
        if removable_relevance.empty:
            break

        weakest = removable_relevance.sort_values(
            [
                "normalized_gain_importance_mean",
                "gain_importance_sum",
                "split_importance_sum",
                "feature",
            ],
            ascending=[True, True, True, True],
        ).iloc[0]
        removed_feature = str(weakest["feature"])
        next_features = [col for col in current_features if col != removed_feature]

        print(
            f"Round pruning [{next_round}]: removing {removed_feature} "
            f"(mean normalized gain={weakest['normalized_gain_importance_mean']:.6g})"
        )
        next_quality, next_regression, next_ranking = evaluate_pruning_state(
            training,
            next_features,
            pruning_config,
        )

        removed_rows.append(
            {
                "round": next_round,
                "removed_feature": removed_feature,
                "feature_family": weakest.get("feature_family", cad_feature_group(removed_feature)),
                "display_feature": weakest.get("display_feature", removed_feature.removeprefix("feature_")),
                "features_before_removal": len(current_features),
                "features_after_removal": len(next_features),
                "cad_features_before_removal": len(removable),
                "cad_features_after_removal": len([col for col in next_features if col.startswith("feature_")]),
                "gain_importance_sum": float(weakest.get("gain_importance_sum", np.nan)),
                "gain_importance_mean": float(weakest.get("gain_importance_mean", np.nan)),
                "split_importance_sum": float(weakest.get("split_importance_sum", np.nan)),
                "split_importance_mean": float(weakest.get("split_importance_mean", np.nan)),
                "normalized_gain_importance_mean": float(weakest.get("normalized_gain_importance_mean", np.nan)),
                "normalized_gain_importance_max": float(weakest.get("normalized_gain_importance_max", np.nan)),
                **quality_delta_columns(current_quality, next_quality),
            }
        )

        round_idx = next_round
        current_features = next_features
        current_quality = next_quality
        current_regression = next_regression
        current_ranking = next_ranking
        quality_rows.append(pruning_quality_row(round_idx, round_idx, removed_feature, current_features, current_quality))
        regression_metric_frames.append(add_round_columns(current_regression, round_idx, round_idx, removed_feature))
        ranking_metric_frames.append(add_round_columns(current_ranking, round_idx, round_idx, removed_feature))

    quality = pd.DataFrame(quality_rows)
    removed = pd.DataFrame(removed_rows)
    best_features, best_row = best_pruning_feature_set(quality, feature_cols)

    quality.to_csv(out_dir / "round_based_pruning_quality_by_round.csv", index=False)
    removed.to_csv(out_dir / "round_based_pruning_removed_feature_relevance.csv", index=False)
    concat_nonempty_frames(regression_metric_frames).to_csv(
        out_dir / "round_based_pruning_regression_metrics_by_round.csv",
        index=False,
    )
    concat_nonempty_frames(ranking_metric_frames).to_csv(
        out_dir / "round_based_pruning_ranking_metrics_by_round.csv",
        index=False,
    )
    concat_nonempty_frames(relevance_detail_frames).to_csv(
        out_dir / "round_based_pruning_relevance_by_round_all_features.csv",
        index=False,
    )
    pd.DataFrame({"feature": best_features}).to_csv(out_dir / "round_based_pruning_best_features.csv", index=False)
    (out_dir / "round_based_pruning_best_round.json").write_text(json.dumps(best_row, indent=2), encoding="utf-8")

    if not config.no_plots:
        plot_round_pruning_quality(
            quality,
            out_dir / "round_based_pruning_quality_vs_removed_features.png",
            config.targets,
        )
        plot_round_pruning_removed_relevance(
            removed,
            out_dir / "round_based_pruning_removed_feature_relevance.png",
        )
        plot_round_pruning_dashboard(
            quality,
            removed,
            out_dir / "round_based_pruning_dashboard.png",
            config.targets,
        )

    return quality, removed, best_features


def save_individual_feature_ablation_outputs(
    training: pd.DataFrame,
    feature_cols: list[str],
    baseline_regression_metrics: pd.DataFrame,
    baseline_ranking_summary: pd.DataFrame,
    config: RunConfig,
    dirs: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop one CAD feature column at a time and measure CV quality loss."""
    out_dir = dirs["feature_ablation"]
    out_dir.mkdir(parents=True, exist_ok=True)
    items = cad_feature_items(feature_cols)
    pd.DataFrame(items).to_csv(out_dir / "individual_feature_ablation_features.csv", index=False)

    if not items:
        return pd.DataFrame(), pd.DataFrame()

    ablation_config = replace(
        config,
        estimators=min(config.estimators, config.feature_ablation_estimators),
    )
    print(
        "Feature ablation baseline: "
        f"{len(feature_cols)} features, {ablation_config.estimators} estimators"
    )
    baseline_artifacts = run_groupkfold_models_and_rankings(training, feature_cols, ablation_config)
    baseline_regression_metrics = overall_regression_metrics_from_artifacts(baseline_artifacts)
    baseline_per_geometry = pd.concat(
        [df for df in baseline_artifacts.ranking_per_geometry.values() if not df.empty],
        ignore_index=True,
    ) if any(not df.empty for df in baseline_artifacts.ranking_per_geometry.values()) else pd.DataFrame()
    baseline_ranking_summary = aggregate_ranking_summary(baseline_per_geometry, config.top_k)
    baseline_regression_metrics.to_csv(out_dir / "individual_feature_ablation_baseline_regression_metrics.csv", index=False)
    baseline_ranking_summary.to_csv(out_dir / "individual_feature_ablation_baseline_ranking_metrics.csv", index=False)

    baseline_by_target = baseline_regression_metrics.set_index("target").to_dict(orient="index")
    baseline_rank = default_strategy_row(baseline_ranking_summary)

    detail_rows = []
    ranking_rows = []
    total_items = len(items)
    for item_idx, item in enumerate(items, start=1):
        feature = item["feature"]
        feature_family = item["feature_family"]
        removed_cols = [feature]
        ablated_features = [col for col in feature_cols if col not in set(removed_cols)]
        if len(ablated_features) == len(feature_cols):
            continue

        print(f"Feature ablation [{item_idx}/{total_items}]: removing {feature}")
        artifacts = run_groupkfold_models_and_rankings(training, ablated_features, ablation_config)
        ablated_metrics = overall_regression_metrics_from_artifacts(artifacts)
        ablated_ranking = aggregate_ranking_summary(
            pd.concat(
                [df for df in artifacts.ranking_per_geometry.values() if not df.empty],
                ignore_index=True,
            )
            if any(not df.empty for df in artifacts.ranking_per_geometry.values())
            else pd.DataFrame(),
            config.top_k,
        )
        ablated_rank = default_strategy_row(ablated_ranking)

        group_losses = []
        rmse_increases_pct = []
        for _, row in ablated_metrics.iterrows():
            target = str(row["target"])
            base = baseline_by_target.get(target, {})
            baseline_rmse = float(base.get("rmse", np.nan))
            ablated_rmse = float(row.get("rmse", np.nan))
            baseline_r2 = float(base.get("r2", np.nan))
            ablated_r2 = float(row.get("r2", np.nan))
            r2_loss = baseline_r2 - ablated_r2 if np.isfinite(baseline_r2) and np.isfinite(ablated_r2) else np.nan
            rmse_increase = ablated_rmse - baseline_rmse if np.isfinite(baseline_rmse) and np.isfinite(ablated_rmse) else np.nan
            rmse_increase_pct = (
                rmse_increase / baseline_rmse * 100.0
                if np.isfinite(rmse_increase) and np.isfinite(baseline_rmse) and baseline_rmse > 0
                else np.nan
            )
            if np.isfinite(r2_loss):
                group_losses.append(r2_loss)
            if np.isfinite(rmse_increase_pct):
                rmse_increases_pct.append(rmse_increase_pct)

            detail_rows.append(
                {
                    "feature": feature,
                    "feature_family": feature_family,
                    "target": target,
                    "remaining_features": len(ablated_features),
                    "baseline_mae": base.get("mae", np.nan),
                    "ablated_mae": row.get("mae", np.nan),
                    "mae_delta": row.get("mae", np.nan) - base.get("mae", np.nan),
                    "baseline_rmse": baseline_rmse,
                    "ablated_rmse": ablated_rmse,
                    "rmse_delta": rmse_increase,
                    "rmse_delta_pct": rmse_increase_pct,
                    "baseline_r2": baseline_r2,
                    "ablated_r2": ablated_r2,
                    "r2_delta": ablated_r2 - baseline_r2,
                    "r2_loss": r2_loss,
                    "baseline_spearman_corr": base.get("spearman_corr", np.nan),
                    "ablated_spearman_corr": row.get("spearman_corr", np.nan),
                    "spearman_delta": row.get("spearman_corr", np.nan) - base.get("spearman_corr", np.nan),
                }
            )

        rank_deltas = {
            f"ranking_{key}_delta": ablated_rank.get(key, np.nan) - baseline_rank.get(key, np.nan)
            for key in set(baseline_rank) | set(ablated_rank)
        }
        max_r2_loss = max(group_losses) if group_losses else np.nan
        mean_r2_loss = float(np.nanmean(group_losses)) if group_losses else np.nan
        max_rmse_increase_pct = max(rmse_increases_pct) if rmse_increases_pct else np.nan
        mean_rmse_increase_pct = float(np.nanmean(rmse_increases_pct)) if rmse_increases_pct else np.nan
        ranking_rows.append(
            {
                "feature": feature,
                "feature_family": feature_family,
                "remaining_features": len(ablated_features),
                "max_r2_loss": max_r2_loss,
                "mean_r2_loss": mean_r2_loss,
                "max_rmse_increase_pct": max_rmse_increase_pct,
                "mean_rmse_increase_pct": mean_rmse_increase_pct,
                "removal_risk_score": max(0.0, max_r2_loss if np.isfinite(max_r2_loss) else 0.0)
                + max(0.0, (max_rmse_increase_pct if np.isfinite(max_rmse_increase_pct) else 0.0) / 100.0),
                **rank_deltas,
            }
        )

    detail = pd.DataFrame(detail_rows)
    ranking = pd.DataFrame(ranking_rows)
    if not ranking.empty:
        ranking = ranking.sort_values(
            ["removal_risk_score", "max_r2_loss", "max_rmse_increase_pct", "feature"],
            ascending=[True, True, True, True],
        )

    detail.to_csv(out_dir / "individual_feature_ablation_by_target.csv", index=False)
    ranking.to_csv(out_dir / "individual_feature_ablation_ranking.csv", index=False)
    if not config.no_plots:
        plot_feature_ablation_by_target(detail, out_dir / "individual_feature_ablation_r2_loss_by_target_top50_safest.png")
        plot_feature_ablation_ranking(ranking, out_dir / "individual_feature_ablation_removal_ranking_top50_safest.png")
    return detail, ranking


def run_groupkfold_models_and_rankings(
    training: pd.DataFrame,
    feature_cols: list[str],
    config: RunConfig,
) -> FoldArtifacts:
    n_groups = training["geometry_key"].nunique()
    if n_groups < 2:
        raise ValueError("GroupKFold needs at least 2 geometry groups.")
    n_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=n_splits)

    regression_predictions = {target: [] for target in config.targets}
    ranking_candidates = {name: [] for name in strategy_definitions(config.ranking_primary_target, config.ranking_secondary_target)}
    ranking_per_geometry = {name: [] for name in ranking_candidates}
    metrics_by_fold_rows = []

    param_cols = available_parameter_columns(training)
    strategies = strategy_definitions(config.ranking_primary_target, config.ranking_secondary_target)
    observed_all = make_observed_candidate_rows(training, param_cols, feature_cols)

    X_all = training[feature_cols]
    groups = training["geometry_key"]

    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_all, training[config.targets[0]], groups=groups), start=1):
        train = training.iloc[train_idx].copy()
        test = training.iloc[test_idx].copy()

        models: dict[str, Pipeline] = {}
        for target in config.targets:
            model = make_lgbm_model(config)
            model.fit(train[feature_cols], pd.to_numeric(train[target], errors="coerce"))
            models[target] = model

            pred = test[["geometry_key", *param_cols, target]].copy()
            pred["prediction"] = model.predict(test[feature_cols])
            pred["fold"] = fold
            pred["target"] = target
            regression_predictions[target].append(pred)
            metrics_by_fold_rows.append(regression_metric_row(target, pred[target], pred["prediction"], fold=fold))

        # Ranking evaluation is done on actually observed candidates for the test geometries.
        test_keys = set(test["geometry_key"])
        fold_candidates = observed_all[observed_all["geometry_key"].isin(test_keys)].copy()
        for target in config.targets:
            fold_candidates[prediction_column(target)] = models[target].predict(fold_candidates[feature_cols])

        for strategy_name, strategy_targets in strategies.items():
            cand, per_geom = evaluate_strategy_candidates(
                fold_candidates,
                strategy_name=strategy_name,
                strategy_targets=strategy_targets,
                primary_actual=config.ranking_primary_target,
                secondary_actual=config.ranking_secondary_target,
                top_k=config.top_k,
                near_optimal_tolerance=config.near_optimal_tolerance,
                fold=fold,
            )
            if not cand.empty:
                ranking_candidates[strategy_name].append(cand)
            if not per_geom.empty:
                ranking_per_geometry[strategy_name].append(per_geom)

    pred_out = {
        target: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for target, parts in regression_predictions.items()
    }
    cand_out = {
        name: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for name, parts in ranking_candidates.items()
    }
    per_geom_out = {
        name: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for name, parts in ranking_per_geometry.items()
    }

    return FoldArtifacts(
        regression_predictions=pred_out,
        ranking_candidates=cand_out,
        ranking_per_geometry=per_geom_out,
        ranking_metrics_by_fold=pd.DataFrame(metrics_by_fold_rows),
    )


def fit_final_models(
    training: pd.DataFrame,
    feature_cols: list[str],
    config: RunConfig,
) -> dict[str, Pipeline]:
    models = {}
    for target in config.targets:
        model = make_lgbm_model(config)
        model.fit(training[feature_cols], pd.to_numeric(training[target], errors="coerce"))
        models[target] = model
    return models


def feature_importance_tables(model: Pipeline, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    booster = model.named_steps["model"].booster_
    gain = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": booster.feature_importance(importance_type="gain"),
            "importance_type": "gain",
        }
    ).sort_values("importance", ascending=False)
    split = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": booster.feature_importance(importance_type="split"),
            "importance_type": "split",
        }
    ).sort_values("importance", ascending=False)
    return gain, split


def permutation_importance_table(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    feature_cols: list[str],
) -> pd.DataFrame:
    sample_n = min(1000, len(X))
    X_sample = X.sample(sample_n, random_state=RANDOM_STATE) if len(X) > sample_n else X
    y_sample = y.loc[X_sample.index]
    result = permutation_importance(
        model,
        X_sample,
        y_sample,
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)


def save_bar_plot(df: pd.DataFrame, path: Path, title: str, value_col: str = "importance", top_n: int = 25) -> None:
    if df.empty:
        return
    top = df.head(top_n).sort_values(value_col, ascending=True)
    plt.figure(figsize=(9, max(5, 0.35 * len(top))))
    plt.barh(top["feature"], top[value_col])
    plt.xlabel(value_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_regression_plots(pred_df: pd.DataFrame, target: str, plot_dir: Path) -> None:
    if pred_df.empty:
        return
    observed = pd.to_numeric(pred_df[target], errors="coerce")
    predicted = pd.to_numeric(pred_df["prediction"], errors="coerce")
    residual = predicted - observed

    plt.figure(figsize=(7, 6))
    plt.scatter(observed, predicted, alpha=0.7)
    lo = min(observed.min(), predicted.min())
    hi = max(observed.max(), predicted.max())
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel(f"Observed {target}")
    plt.ylabel(f"Predicted {target}")
    plt.title(f"Prediction vs observed: {target}")
    plt.tight_layout()
    plt.savefig(plot_dir / f"prediction_vs_observed_{target}.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(predicted, residual, alpha=0.7)
    plt.axhline(0.0, linestyle="--")
    plt.xlabel(f"Predicted {target}")
    plt.ylabel("Residual")
    plt.title(f"Residuals vs prediction: {target}")
    plt.tight_layout()
    plt.savefig(plot_dir / f"residuals_vs_prediction_{target}.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 5))
    residual.hist(bins=30)
    plt.xlabel("Residual")
    plt.ylabel("count")
    plt.title(f"Residual distribution: {target}")
    plt.tight_layout()
    plt.savefig(plot_dir / f"residual_distribution_{target}.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 5))
    for fold, group in pred_df.groupby("fold"):
        plt.scatter(group[target], group["prediction"], alpha=0.65, label=f"fold {fold}")
    plt.xlabel(f"Observed {target}")
    plt.ylabel(f"Predicted {target}")
    plt.title(f"Observed vs predicted by fold: {target}")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / f"observed_vs_predicted_by_fold_{target}.png", dpi=180)
    plt.close()


def save_data_quality_outputs(df: pd.DataFrame, training: pd.DataFrame, dirs: dict[str, Path], param_cols: list[str], config: RunConfig) -> pd.DataFrame:
    data_dir = dirs["data_quality"]
    plot_dir = dirs["data_quality"]
    summary = pd.DataFrame(
        [
            {
                "rows_total": int(len(df)),
                "rows_quality_training": int(len(training)),
                "geometries_total": int(df["geometry_key"].nunique()),
                "geometries_quality_training": int(training["geometry_key"].nunique()),
                "unique_parameter_combinations": int(training[param_cols].drop_duplicates().shape[0]) if param_cols else 0,
                "failed_mesh_runs": int(df["status"].eq("failed").sum()) if "status" in df.columns else 0,
                "ok_mesh_runs": int(df["status"].eq("ok").sum()) if "status" in df.columns else 0,
            }
        ]
    )
    summary.to_csv(data_dir / "data_quality_summary.csv", index=False)

    missing = (
        df.isna().sum()
        .rename("missing_count")
        .reset_index()
        .rename(columns={"index": "column"})
    )
    missing["missing_ratio"] = missing["missing_count"] / max(len(df), 1)
    missing.sort_values("missing_count", ascending=False).to_csv(data_dir / "missing_values_by_column.csv", index=False)

    numeric = df.select_dtypes(include=[np.number])
    constant = [
        {"column": col, "unique_values": int(numeric[col].nunique(dropna=True))}
        for col in numeric.columns
        if numeric[col].nunique(dropna=True) <= 1
    ]
    pd.DataFrame(constant).to_csv(data_dir / "constant_numeric_features.csv", index=False)
    missing[missing["missing_ratio"] >= 0.5].to_csv(data_dir / "high_missing_columns.csv", index=False)

    for target in config.targets:
        training[target].describe().to_frame("value").to_csv(data_dir / f"target_distribution_{target}.csv")
        if not config.no_plots:
            plt.figure(figsize=(7, 5))
            training[target].hist(bins=30)
            plt.xlabel(target)
            plt.ylabel("count")
            plt.title(f"Distribution: {target}")
            plt.tight_layout()
            plt.savefig(plot_dir / f"target_distribution_{target}.png", dpi=180)
            plt.close()

    for col in param_cols:
        counts = training[col].value_counts(dropna=False).sort_index()
        counts.rename("count").to_csv(data_dir / f"parameter_distribution_{col}.csv")
        if not config.no_plots:
            plt.figure(figsize=(7, 4))
            counts.plot(kind="bar")
            plt.xlabel(col)
            plt.ylabel("count")
            plt.title(f"Parameter distribution: {col}")
            plt.tight_layout()
            plt.savefig(plot_dir / f"parameter_distribution_{col}.png", dpi=180)
            plt.close()

    if not config.no_plots:
        top_missing = missing.sort_values("missing_count", ascending=False).head(30).sort_values("missing_count")
        plt.figure(figsize=(9, max(5, 0.3 * len(top_missing))))
        plt.barh(top_missing["column"], top_missing["missing_count"])
        plt.xlabel("missing count")
        plt.title("Missing values top 30")
        plt.tight_layout()
        plt.savefig(plot_dir / "missing_values_top30.png", dpi=180)
        plt.close()
    return summary


def numeric_quantile(df: pd.DataFrame, column: str, q: float) -> float:
    if column not in df.columns:
        return np.nan
    values = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return float(values.quantile(q)) if len(values) else np.nan


def first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in df.columns:
            return column
    return None


def add_audit_flag(flags: list[str], condition: bool, label: str) -> None:
    if bool(condition):
        flags.append(label)


def save_atypical_geometry_audit(df: pd.DataFrame, dirs: dict[str, Path]) -> pd.DataFrame:
    """Flag suspicious files/geometries and explain the reason in one row per file."""
    if df.empty:
        out = pd.DataFrame()
        out.to_csv(dirs["data_quality"] / "atypical_geometry_audit.csv", index=False)
        return out

    work = df.copy()
    key_col = first_existing_column(work, ["file", "geometry", "geometry_key"])
    if key_col is None:
        work["audit_file"] = np.arange(len(work)).astype(str)
        key_col = "audit_file"
    work["_audit_key"] = work[key_col].astype(str)

    if "status" in work.columns:
        work["_status_norm"] = work["status"].astype(str).str.strip().str.lower()
    else:
        work["_status_norm"] = "unknown"

    work["_ok_run"] = work["_status_norm"].eq("ok")
    work["_failed_run"] = work["_status_norm"].eq("failed")
    work["_has_quality"] = work[["min_quality", "avg_quality"]].notna().all(axis=1) if {"min_quality", "avg_quality"}.issubset(work.columns) else False

    if "file" not in work.columns and "geometry" in work.columns:
        work["file"] = work["geometry"].astype(str)
    if "file" not in work.columns:
        work["file"] = work[key_col].astype(str)

    base = work.groupby("_audit_key", dropna=False).agg(
        file=("file", "first"),
        geometry=("geometry", "first") if "geometry" in work.columns else ("file", "first"),
        geometry_key=("geometry_key", "first") if "geometry_key" in work.columns else ("file", "first"),
        rows=("_audit_key", "size"),
        ok_rows=("_ok_run", "sum"),
        failed_rows=("_failed_run", "sum"),
        quality_rows=("_has_quality", "sum"),
        min_quality_min=("min_quality", "min") if "min_quality" in work.columns else (key_col, "size"),
        min_quality_mean=("min_quality", "mean") if "min_quality" in work.columns else (key_col, "size"),
        min_quality_max=("min_quality", "max") if "min_quality" in work.columns else (key_col, "size"),
        avg_quality_min=("avg_quality", "min") if "avg_quality" in work.columns else (key_col, "size"),
        avg_quality_mean=("avg_quality", "mean") if "avg_quality" in work.columns else (key_col, "size"),
        avg_quality_max=("avg_quality", "max") if "avg_quality" in work.columns else (key_col, "size"),
        runtime_seconds_max=("runtime_seconds", "max") if "runtime_seconds" in work.columns else (key_col, "size"),
        num_nodes_max=("num_nodes", "max") if "num_nodes" in work.columns else (key_col, "size"),
    ).reset_index()

    base["failed_rows"] = pd.to_numeric(base["failed_rows"], errors="coerce").fillna(0).astype(int)
    base["ok_rows"] = pd.to_numeric(base["ok_rows"], errors="coerce").fillna(0).astype(int)
    base["quality_rows"] = pd.to_numeric(base["quality_rows"], errors="coerce").fillna(0).astype(int)
    base["failure_rate"] = base["failed_rows"] / base["rows"].replace(0, np.nan)

    feature_cols = [
        "feature_status",
        "feature_backend",
        "feature_error",
        "feature_file_size_bytes",
        "feature_bbox_diag",
        "feature_bbox_aspect_ratio",
        "feature_solid_count",
        "feature_shell_count",
        "feature_face_count",
        "feature_edge_count",
        "feature_edge_length_min",
        "feature_edge_length_p01",
        "feature_edge_length_p05",
        "feature_effective_edge_length_min",
        "feature_face_area_min",
        "feature_face_area_p01",
        "feature_face_area_p05",
        "feature_face_aspect_proxy_p95",
        "feature_face_aspect_proxy_p99",
        "feature_face_aspect_proxy_max",
        "feature_small_feature_size_estimate",
        "feature_small_feature_ratio_to_bbox",
        "feature_small_edge_ratio_lt_0_001_bbox",
        "feature_small_edge_ratio_lt_0_005_bbox",
        "feature_small_face_ratio_lt_0_0001_bbox",
        "feature_curved_entity_ratio",
        "feature_surface_area",
        "feature_volume",
    ]
    available_features = [col for col in feature_cols if col in work.columns]
    if available_features:
        feature_one = work[["_audit_key", *available_features]].drop_duplicates(subset=["_audit_key"]).copy()
        base = base.merge(feature_one, on="_audit_key", how="left")

    expected_rows = int(base["rows"].mode().iloc[0]) if not base["rows"].mode().empty else 0
    thresholds = {
        "best_min_q10": numeric_quantile(base, "min_quality_max", 0.10),
        "best_avg_q10": numeric_quantile(base, "avg_quality_max", 0.10),
        "runtime_max_q95": numeric_quantile(base, "runtime_seconds_max", 0.95),
        "nodes_max_q95": numeric_quantile(base, "num_nodes_max", 0.95),
        "face_aspect_max_q95": numeric_quantile(base, "feature_face_aspect_proxy_max", 0.95),
        "face_aspect_p95_q95": numeric_quantile(base, "feature_face_aspect_proxy_p95", 0.95),
        "small_feature_ratio_q05": numeric_quantile(base, "feature_small_feature_ratio_to_bbox", 0.05),
        "edge_length_min_q05": numeric_quantile(base, "feature_edge_length_min", 0.05),
        "curved_entity_ratio_q95": numeric_quantile(base, "feature_curved_entity_ratio", 0.95),
    }

    scores: list[int] = []
    flags_column: list[str] = []
    for _, row in base.iterrows():
        flags: list[str] = []
        add_audit_flag(flags, expected_rows > 0 and int(row["rows"]) != expected_rows, f"unexpected_run_count={int(row['rows'])}_expected_{expected_rows}")
        add_audit_flag(flags, row["failure_rate"] >= 0.67, f"high_failure_rate={row['failure_rate']:.2f}")
        add_audit_flag(flags, row["ok_rows"] <= max(1, int(0.33 * max(expected_rows, 1))), f"low_ok_rows={int(row['ok_rows'])}")
        add_audit_flag(flags, row["quality_rows"] == 0, "no_quality_rows")
        add_audit_flag(flags, pd.notna(row.get("min_quality_max")) and pd.notna(thresholds["best_min_q10"]) and row["min_quality_max"] <= thresholds["best_min_q10"], "best_min_quality_bottom10pct")
        add_audit_flag(flags, pd.notna(row.get("avg_quality_max")) and pd.notna(thresholds["best_avg_q10"]) and row["avg_quality_max"] <= thresholds["best_avg_q10"], "best_avg_quality_bottom10pct")
        add_audit_flag(flags, pd.notna(row.get("runtime_seconds_max")) and pd.notna(thresholds["runtime_max_q95"]) and row["runtime_seconds_max"] >= thresholds["runtime_max_q95"], "runtime_max_top5pct")
        add_audit_flag(flags, pd.notna(row.get("num_nodes_max")) and pd.notna(thresholds["nodes_max_q95"]) and row["num_nodes_max"] >= thresholds["nodes_max_q95"], "num_nodes_max_top5pct")
        add_audit_flag(flags, str(row.get("feature_status", "ok")).lower() not in ("ok", "nan", ""), f"feature_status={row.get('feature_status')}")
        add_audit_flag(flags, pd.notna(row.get("feature_volume")) and row["feature_volume"] <= 0, "nonpositive_volume")
        add_audit_flag(flags, pd.notna(row.get("feature_surface_area")) and row["feature_surface_area"] <= 0, "nonpositive_surface_area")
        add_audit_flag(flags, pd.notna(row.get("feature_face_aspect_proxy_max")) and pd.notna(thresholds["face_aspect_max_q95"]) and row["feature_face_aspect_proxy_max"] >= thresholds["face_aspect_max_q95"], "face_aspect_max_top5pct")
        add_audit_flag(flags, pd.notna(row.get("feature_face_aspect_proxy_max")) and row["feature_face_aspect_proxy_max"] >= 1e6, "face_aspect_max_gt_1e6")
        add_audit_flag(flags, pd.notna(row.get("feature_face_aspect_proxy_p95")) and pd.notna(thresholds["face_aspect_p95_q95"]) and row["feature_face_aspect_proxy_p95"] >= thresholds["face_aspect_p95_q95"], "face_aspect_p95_top5pct")
        add_audit_flag(flags, pd.notna(row.get("feature_small_feature_ratio_to_bbox")) and pd.notna(thresholds["small_feature_ratio_q05"]) and row["feature_small_feature_ratio_to_bbox"] <= thresholds["small_feature_ratio_q05"], "small_feature_ratio_bottom5pct")
        add_audit_flag(flags, pd.notna(row.get("feature_small_feature_ratio_to_bbox")) and row["feature_small_feature_ratio_to_bbox"] <= 0.001, "small_feature_ratio_le_0.001")
        add_audit_flag(flags, pd.notna(row.get("feature_edge_length_min")) and pd.notna(thresholds["edge_length_min_q05"]) and row["feature_edge_length_min"] <= thresholds["edge_length_min_q05"], "edge_length_min_bottom5pct")
        add_audit_flag(flags, pd.notna(row.get("feature_curved_entity_ratio")) and pd.notna(thresholds["curved_entity_ratio_q95"]) and row["feature_curved_entity_ratio"] >= thresholds["curved_entity_ratio_q95"], "curved_entity_ratio_top5pct")

        score = 0
        for flag in flags:
            if flag.startswith("high_failure_rate") or flag.startswith("low_ok_rows") or flag == "no_quality_rows":
                score += 3
            elif "bottom10pct" in flag or "top5pct" in flag or "gt_1e6" in flag:
                score += 2
            else:
                score += 1
        scores.append(score)
        flags_column.append("; ".join(flags))

    base["suspicion_score"] = scores
    base["suspicion_flags"] = flags_column
    base = base.drop(columns=["_audit_key"], errors="ignore")
    first_cols = ["file", "geometry", "geometry_key", "suspicion_score", "suspicion_flags", "rows", "ok_rows", "failed_rows", "quality_rows", "failure_rate"]
    ordered_cols = [col for col in first_cols if col in base.columns] + [col for col in base.columns if col not in first_cols]
    audit = base[ordered_cols].sort_values(["suspicion_score", "failure_rate", "failed_rows"], ascending=[False, False, False])
    audit.to_csv(dirs["data_quality"] / "atypical_geometry_audit.csv", index=False)
    audit.head(30).to_csv(dirs["data_quality"] / "atypical_geometry_audit_top30.csv", index=False)

    summary = {
        "expected_rows_per_file": expected_rows,
        "geometries_total": int(len(audit)),
        "geometries_with_flags": int((audit["suspicion_score"] > 0).sum()),
        "thresholds": thresholds,
        "audit_csv": str(dirs["data_quality"] / "atypical_geometry_audit.csv"),
    }
    (dirs["data_quality"] / "atypical_geometry_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return audit


def build_final_candidate_grid(training: pd.DataFrame, feature_cols: list[str], param_cols: list[str]) -> pd.DataFrame:
    observed_param_combos = (
        training[param_cols]
        .dropna()
        .drop_duplicates()
        .sort_values(param_cols)
        .reset_index(drop=True)
    )
    geom_feature_cols = [col for col in feature_cols if col not in param_cols]
    geom_cols = ["geometry_key", *geom_feature_cols]
    for optional in ["geometry", "file"]:
        if optional in training.columns and optional not in geom_cols:
            geom_cols.append(optional)
    geom_unique = training[geom_cols].drop_duplicates(subset=["geometry_key"]).copy()

    rows = []
    for _, geom_row in geom_unique.iterrows():
        for _, param_row in observed_param_combos.iterrows():
            row = {"geometry_key": geom_row["geometry_key"]}
            for optional in ["geometry", "file"]:
                if optional in geom_row.index:
                    row[optional] = geom_row[optional]
            for col in geom_feature_cols:
                row[col] = geom_row[col]
            for col in param_cols:
                row[col] = param_row[col]
            rows.append(row)
    return pd.DataFrame(rows)


def add_model_predictions(grid: pd.DataFrame, models: dict[str, Pipeline], feature_cols: list[str], targets: list[str]) -> pd.DataFrame:
    out = grid.copy()
    for target in targets:
        out[prediction_column(target)] = models[target].predict(out[feature_cols])
    return out


def save_final_recommendations(
    training: pd.DataFrame,
    models: dict[str, Pipeline],
    feature_cols: list[str],
    param_cols: list[str],
    config: RunConfig,
    dirs: dict[str, Path],
) -> pd.DataFrame:
    grid = build_final_candidate_grid(training, feature_cols, param_cols)
    predictions = add_model_predictions(grid, models, feature_cols, config.targets)
    sort_cols = [prediction_column(config.ranking_primary_target)]
    if config.ranking_secondary_target:
        sort_cols.append(prediction_column(config.ranking_secondary_target))
    ranked_parts = []
    for _, group in predictions.groupby("geometry_key", sort=False):
        ranked = group.sort_values(sort_cols, ascending=[False] * len(sort_cols), kind="mergesort").copy()
        ranked["rank"] = np.arange(1, len(ranked) + 1)
        ranked["ranking_strategy"] = "final_configured_primary_secondary"
        ranked_parts.append(ranked)
    ranked_all = pd.concat(ranked_parts, ignore_index=True) if ranked_parts else pd.DataFrame()
    out_cols = [
        "geometry_key",
        "rank",
        *[col for col in PARAMETER_COLUMNS if col in ranked_all.columns],
        *[prediction_column(target) for target in config.targets if prediction_column(target) in ranked_all.columns],
        "ranking_strategy",
    ]
    if "geometry" in ranked_all.columns:
        out_cols.insert(1, "geometry")
    ranked_all[out_cols].to_csv(dirs["recommendations"] / "final_all_candidate_predictions.csv", index=False)
    for k in [1, 3, 5]:
        ranked_all[ranked_all["rank"] <= k][out_cols].to_csv(
            dirs["recommendations"] / f"final_top{k}_recommendations.csv",
            index=False,
        )
    return ranked_all


def save_interpretability_outputs(
    training: pd.DataFrame,
    models: dict[str, Pipeline],
    feature_cols: list[str],
    config: RunConfig,
    dirs: dict[str, Path],
) -> dict[str, dict[str, pd.DataFrame]]:
    outputs: dict[str, dict[str, pd.DataFrame]] = {}
    X = training[feature_cols]
    for target, model in models.items():
        y = pd.to_numeric(training[target], errors="coerce")
        gain, split = feature_importance_tables(model, feature_cols)
        perm = permutation_importance_table(model, X, y, feature_cols)
        outputs[target] = {"gain": gain, "split": split, "permutation": perm}
        gain.to_csv(dirs["explainability"] / f"feature_importance_gain_{target}.csv", index=False)
        split.to_csv(dirs["explainability"] / f"feature_importance_split_{target}.csv", index=False)
        perm.to_csv(dirs["explainability"] / f"permutation_importance_{target}.csv", index=False)

        if not config.no_plots:
            save_bar_plot(gain, dirs["importance_plots"] / f"feature_importance_gain_{target}_top25.png", f"Gain importance: {target}")
            save_bar_plot(split, dirs["importance_plots"] / f"feature_importance_split_{target}_top25.png", f"Split importance: {target}")
            save_bar_plot(
                perm.rename(columns={"importance_mean": "importance"}),
                dirs["importance_plots"] / f"permutation_importance_{target}_top25.png",
                f"Permutation importance: {target}",
            )
    return outputs


def save_shap_outputs(
    training: pd.DataFrame,
    models: dict[str, Pipeline],
    feature_cols: list[str],
    importance_outputs: dict[str, dict[str, pd.DataFrame]],
    config: RunConfig,
    dirs: dict[str, Path],
) -> None:
    if config.no_shap or config.no_plots:
        return
    try:
        import shap  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        (dirs["shap_plots"] / "SHAP_NOT_AVAILABLE.txt").write_text(
            f"SHAP skipped because import failed: {exc}",
            encoding="utf-8",
        )
        print(f"SHAP skipped: {exc}")
        return

    sample_n = min(1000, len(training))
    sample = training.sample(sample_n, random_state=RANDOM_STATE) if len(training) > sample_n else training
    X_sample = sample[feature_cols]

    for target, model in models.items():
        target_dir = dirs["shap_plots"] / target
        dep_dir = dirs["shap_plots"] / f"shap_dependence_{target}_top_features"
        target_dir.mkdir(parents=True, exist_ok=True)
        dep_dir.mkdir(parents=True, exist_ok=True)
        try:
            imputer = model.named_steps["imputer"]
            lgbm_model = model.named_steps["model"]
            X_imp = imputer.transform(X_sample)
            explainer = shap.TreeExplainer(lgbm_model)
            shap_values = explainer.shap_values(X_imp)

            plt.figure()
            shap.summary_plot(shap_values, X_imp, feature_names=feature_cols, show=False)
            plt.tight_layout()
            plt.savefig(target_dir / f"shap_summary_beeswarm_{target}.png", dpi=180)
            plt.close()

            plt.figure()
            shap.summary_plot(shap_values, X_imp, feature_names=feature_cols, plot_type="bar", show=False)
            plt.tight_layout()
            plt.savefig(target_dir / f"shap_summary_bar_{target}.png", dpi=180)
            plt.close()

            top_features = importance_outputs[target]["gain"]["feature"].head(5).tolist()
            for feature in top_features:
                feature_idx = feature_cols.index(feature)
                plt.figure()
                shap.dependence_plot(feature_idx, shap_values, X_imp, feature_names=feature_cols, show=False)
                plt.tight_layout()
                plt.savefig(dep_dir / f"shap_dependence_{target}_{safe_filename(feature)}.png", dpi=180)
                plt.close()
        except Exception as exc:  # noqa: BLE001
            (target_dir / "SHAP_FAILED.txt").write_text(str(exc), encoding="utf-8")
            print(f"SHAP failed for {target}: {exc}")


def safe_filename(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)[:160]


def save_partial_dependence_outputs(
    training: pd.DataFrame,
    models: dict[str, Pipeline],
    feature_cols: list[str],
    importance_outputs: dict[str, dict[str, pd.DataFrame]],
    config: RunConfig,
    dirs: dict[str, Path],
) -> None:
    if config.no_plots:
        return
    X = training[feature_cols]
    for target, model in models.items():
        top_geom = [
            feature
            for feature in importance_outputs[target]["gain"]["feature"].tolist()
            if feature.startswith("feature_")
        ][:5]
        pd_features = [col for col in PARAMETER_COLUMNS if col in feature_cols] + top_geom
        for feature in pd_features:
            try:
                PartialDependenceDisplay.from_estimator(model, X, [feature], kind="average")
                plt.tight_layout()
                plt.savefig(dirs["pdp_plots"] / f"partial_dependence_{target}_{safe_filename(feature)}.png", dpi=180)
                plt.close()
            except Exception as exc:  # noqa: BLE001
                print(f"Partial dependence skipped for {target}/{feature}: {exc}")
                plt.close()
            try:
                PartialDependenceDisplay.from_estimator(model, X, [feature], kind="individual", subsample=50, random_state=RANDOM_STATE)
                plt.tight_layout()
                plt.savefig(dirs["pdp_plots"] / f"ice_{target}_{safe_filename(feature)}.png", dpi=180)
                plt.close()
            except Exception as exc:  # noqa: BLE001
                print(f"ICE skipped for {target}/{feature}: {exc}")
                plt.close()


def save_parameter_sensitivity_outputs(
    final_predictions: pd.DataFrame,
    config: RunConfig,
    dirs: dict[str, Path],
) -> None:
    if final_predictions.empty:
        return
    for target in config.targets:
        pred_col = prediction_column(target)
        if pred_col not in final_predictions.columns:
            continue
        for param in PARAMETER_COLUMNS:
            if param not in final_predictions.columns:
                continue
            effect = final_predictions.groupby(param, dropna=False)[pred_col].agg(["count", "mean", "median", "std"]).reset_index()
            effect.to_csv(dirs["recommendations"] / f"parameter_effect_{target}_{param}.csv", index=False)
            if not config.no_plots:
                plt.figure(figsize=(7, 4))
                plt.plot(effect[param], effect["mean"], marker="o")
                plt.xlabel(param)
                plt.ylabel(f"mean predicted {target}")
                plt.title(f"Parameter effect: {target} vs {param}")
                plt.tight_layout()
                plt.savefig(dirs["sensitivity_plots"] / f"parameter_effect_{target}_{param}.png", dpi=180)
                plt.close()

        if "size_factor" in final_predictions.columns and "maximum_refinement" in final_predictions.columns:
            heat = final_predictions.pivot_table(
                index="maximum_refinement",
                columns="size_factor",
                values=pred_col,
                aggfunc="mean",
            )
            heat.to_csv(dirs["recommendations"] / f"parameter_heatmap_{target}_size_factor_vs_maximum_refinement.csv")
            if not config.no_plots:
                plt.figure(figsize=(7, 5))
                plt.imshow(heat.values, aspect="auto", origin="lower")
                plt.xticks(range(len(heat.columns)), [str(v) for v in heat.columns])
                plt.yticks(range(len(heat.index)), [str(v) for v in heat.index])
                plt.xlabel("size_factor")
                plt.ylabel("maximum_refinement")
                plt.title(f"Predicted {target}: size_factor vs maximum_refinement")
                plt.colorbar(label=f"mean predicted {target}")
                plt.tight_layout()
                plt.savefig(dirs["sensitivity_plots"] / f"parameter_heatmap_{target}_size_factor_vs_maximum_refinement.png", dpi=180)
                plt.close()


def save_error_analysis(
    ranking_per_geometry: pd.DataFrame,
    regression_predictions: dict[str, pd.DataFrame],
    default_strategy: str,
    dirs: dict[str, Path],
) -> None:
    err_dir = dirs["error_analysis"]
    if not ranking_per_geometry.empty:
        default_rows = ranking_per_geometry[ranking_per_geometry["ranking_strategy"].eq(default_strategy)].copy()
        if not default_rows.empty:
            default_rows.sort_values(
                ["actual_rank_of_predicted_top1", "actual_primary_regret_top1"],
                ascending=[False, False],
            ).head(50).to_csv(err_dir / "worst_top1_recommendations.csv", index=False)
            default_rows.sort_values("actual_min_quality_regret_top1", ascending=False).head(50).to_csv(
                err_dir / "largest_min_quality_regret_geometries.csv",
                index=False,
            )
            default_rows.sort_values("actual_avg_quality_regret_top1", ascending=False).head(50).to_csv(
                err_dir / "largest_avg_quality_regret_geometries.csv",
                index=False,
            )

    for target, pred in regression_predictions.items():
        if pred.empty:
            continue
        temp = pred.copy()
        temp["abs_error"] = (pd.to_numeric(temp["prediction"], errors="coerce") - pd.to_numeric(temp[target], errors="coerce")).abs()
        temp.groupby("geometry_key", as_index=False)["abs_error"].agg(["mean", "median", "max", "count"]).reset_index().to_csv(
            err_dir / f"prediction_errors_by_geometry_{target}.csv",
            index=False,
        )
        param_cols = [col for col in PARAMETER_COLUMNS if col in temp.columns]
        if param_cols:
            temp.groupby(param_cols, as_index=False)["abs_error"].agg(["mean", "median", "max", "count"]).reset_index().to_csv(
                err_dir / f"prediction_errors_by_parameter_combo_{target}.csv",
                index=False,
            )


def make_zip_of_outputs(output_dir: Path) -> Path:
    zip_path = output_dir.parent / f"{output_dir.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in output_dir.rglob("*"):
            if path.is_file():
                zf.write(path, path.relative_to(output_dir.parent))
    return zip_path


def write_output_manifest(output_dir: Path) -> Path:
    rows = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(output_dir).as_posix()
        rows.append(
            {
                "relative_path": rel,
                "suffix": path.suffix.lower(),
                "size_bytes": int(path.stat().st_size),
                "folder": path.parent.relative_to(output_dir).as_posix() if path.parent != output_dir else ".",
            }
        )
    manifest = pd.DataFrame(rows)
    manifest_path = output_dir / "output_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return manifest_path


def rel_link(output_dir: Path, path: str | Path) -> str:
    try:
        return Path(path).resolve().relative_to(output_dir.resolve()).as_posix()
    except Exception:
        return str(path).replace("\\", "/")


def html_table(df: pd.DataFrame, max_rows: int = 12) -> str:
    if df.empty:
        return "<p>No rows.</p>"
    view = df.head(max_rows).copy()
    try:
        return view.to_html(index=False, border=0, classes="data-table")
    except Exception:
        return "<pre>" + html.escape(view.to_string(index=False)) + "</pre>"


def write_insights_index(
    config: RunConfig,
    run_summary: dict[str, Any],
    regression_metrics: pd.DataFrame,
    ranking_summary: pd.DataFrame,
    round_pruning_quality: pd.DataFrame,
    round_pruning_removed: pd.DataFrame,
    feature_ablation_ranking: pd.DataFrame,
    atypical_audit: pd.DataFrame,
    dirs: dict[str, Path],
) -> Path:
    index_path = config.output_dir / "INSIGHTS_INDEX.html"
    round_dir = dirs["round_pruning"]
    cards = [
        ("Model report", dirs["reports"] / "model_report.md"),
        ("Run summary", config.output_dir / "run_summary.json"),
        ("Output manifest", config.output_dir / "output_manifest.csv"),
        ("Round pruning quality CSV", round_dir / "round_based_pruning_quality_by_round.csv"),
        ("Round pruning removed features CSV", round_dir / "round_based_pruning_removed_feature_relevance.csv"),
        ("Final Top-1 recommendations", dirs["recommendations"] / "final_top1_recommendations.csv"),
        ("Final Top-3 recommendations", dirs["recommendations"] / "final_top3_recommendations.csv"),
        ("Atypical geometry audit", dirs["data_quality"] / "atypical_geometry_audit.csv"),
    ]
    plot_paths = [
        round_dir / "round_based_pruning_dashboard.png",
        round_dir / "round_based_pruning_quality_vs_removed_features.png",
        round_dir / "round_based_pruning_removed_feature_relevance.png",
    ]
    plot_paths.extend(sorted(dirs["regression_plots"].glob("*.png"))[:4])
    plot_paths.extend(sorted(dirs["importance_plots"].glob("*.png"))[:4])

    best_round_text = "No round pruning rows available."
    if not round_pruning_quality.empty and "mean_r2" in round_pruning_quality:
        best = round_pruning_quality.copy()
        best["_mean_r2_sort"] = pd.to_numeric(best["mean_r2"], errors="coerce").fillna(-np.inf)
        best = best.sort_values(["_mean_r2_sort", "removed_features_count"], ascending=[False, False]).iloc[0]
        best_round_text = (
            f"Best round by mean R2: round {best.get('round')}, "
            f"removed CAD features {best.get('removed_features_count')}, "
            f"remaining features {best.get('remaining_features')}, "
            f"mean R2 {float(best.get('mean_r2', np.nan)):.4f}."
        )

    links_html = "\n".join(
        f'<li><a href="{html.escape(rel_link(config.output_dir, path))}">{html.escape(label)}</a></li>'
        for label, path in cards
        if Path(path).exists()
    )
    plots_html = "\n".join(
        f'<figure><a href="{html.escape(rel_link(config.output_dir, path))}"><img src="{html.escape(rel_link(config.output_dir, path))}" alt="{html.escape(path.name)}"></a><figcaption>{html.escape(path.name)}</figcaption></figure>'
        for path in plot_paths
        if path.exists()
    )

    run_summary_html = html_table(pd.DataFrame([run_summary]).T.reset_index().rename(columns={"index": "metric", 0: "value"}), max_rows=50)
    regression_html = html_table(regression_metrics, max_rows=20)
    ranking_html = html_table(ranking_summary, max_rows=20)
    pruning_html = html_table(round_pruning_quality, max_rows=20)
    removed_html = html_table(round_pruning_removed, max_rows=20)
    ablation_html = html_table(feature_ablation_ranking, max_rows=20)
    audit_html = html_table(atypical_audit, max_rows=20)

    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>LightGBM Mesher Recommender Insights</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 28px; color: #1f2933; line-height: 1.45; }}
    h1, h2 {{ color: #102a43; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; }}
    figure {{ margin: 0; border: 1px solid #d9e2ec; padding: 10px; border-radius: 6px; background: #f8fafc; }}
    img {{ width: 100%; height: auto; display: block; }}
    figcaption {{ margin-top: 8px; font-size: 13px; color: #52606d; }}
    .data-table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-bottom: 18px; }}
    .data-table th, .data-table td {{ border: 1px solid #d9e2ec; padding: 6px 8px; text-align: left; vertical-align: top; }}
    .data-table th {{ background: #eef2f7; }}
    code {{ background: #eef2f7; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>LightGBM Mesher Recommender Insights</h1>
  <p>This file is the start page for the downloaded Colab result bundle.</p>

  <h2>Key Files</h2>
  <ul>{links_html}</ul>

  <h2>Round-Based Pruning</h2>
  <p>{html.escape(best_round_text)}</p>
  <div class="grid">{plots_html}</div>

  <h2>Run Summary</h2>
  {run_summary_html}

  <h2>Regression Metrics</h2>
  {regression_html}

  <h2>Ranking Strategy Comparison</h2>
  {ranking_html}

  <h2>Round Pruning Quality by Round</h2>
  {pruning_html}

  <h2>Removed Feature Relevance</h2>
  {removed_html}

  <h2>Individual Feature Ablation</h2>
  {ablation_html}

  <h2>Atypical Geometry Audit</h2>
  {audit_html}
</body>
</html>
"""
    index_path.write_text(html_text, encoding="utf-8")
    return index_path


def download_zip_in_colab(zip_path: Path, enabled: bool = True) -> bool:
    if not enabled:
        return False
    try:
        from google.colab import files as colab_files  # type: ignore[import-not-found]
    except Exception:
        print(f"ZIP is ready for manual download: {zip_path}")
        return False
    print(f"Starting Colab download: {zip_path}")
    colab_files.download(str(zip_path))
    return True


def write_report(
    config: RunConfig,
    data_quality_summary: pd.DataFrame,
    atypical_audit: pd.DataFrame,
    feature_cols: list[str],
    regression_metrics: pd.DataFrame,
    ranking_summary: pd.DataFrame,
    strategy_comparison: pd.DataFrame,
    round_pruning_quality: pd.DataFrame,
    round_pruning_removed: pd.DataFrame,
    importance_outputs: dict[str, dict[str, pd.DataFrame]],
    dirs: dict[str, Path],
) -> Path:
    report = dirs["reports"] / "model_report.md"
    lines: list[str] = []
    lines.append("# LightGBM Mesher Recommender Report")
    lines.append("")
    lines.append("## Dataset")
    lines.append(markdown_table(data_quality_summary))
    lines.append("")
    lines.append("## Atypical Geometry Audit")
    if atypical_audit.empty:
        lines.append("No atypical geometry audit rows were generated.")
    else:
        audit_cols = [
            col
            for col in [
                "file",
                "suspicion_score",
                "suspicion_flags",
                "ok_rows",
                "failed_rows",
                "failure_rate",
                "min_quality_max",
                "avg_quality_max",
            ]
            if col in atypical_audit.columns
        ]
        flagged = atypical_audit[atypical_audit["suspicion_score"] > 0] if "suspicion_score" in atypical_audit.columns else atypical_audit
        lines.append(f"Flagged files/geometries: {len(flagged)}")
        lines.append(markdown_table(atypical_audit[audit_cols].head(15) if audit_cols else atypical_audit.head(15)))
        lines.append("Full CSV: `data_quality/atypical_geometry_audit.csv`")
    lines.append("")
    lines.append("## Targets")
    lines.append(", ".join(config.targets))
    lines.append("")
    lines.append("## Model Parameters")
    lines.append(
        f"estimators={config.estimators}, learning_rate={config.learning_rate}, "
        f"num_leaves={config.num_leaves}, random_state={RANDOM_STATE}"
    )
    lines.append("")
    lines.append("## Features")
    lines.append(f"Feature count: {len(feature_cols)}")
    lines.append("")
    lines.append("```text")
    lines.extend(feature_cols)
    lines.append("```")
    lines.append("")
    lines.append("## Regression Metrics")
    lines.append(markdown_table(regression_metrics))
    lines.append("")
    lines.append("## Ranking Metrics")
    lines.append(markdown_table(ranking_summary))
    lines.append("")
    lines.append("## Ranking Strategy Comparison")
    lines.append(markdown_table(strategy_comparison))
    lines.append("")

    lines.append("## Round-Based Feature Pruning")
    if round_pruning_quality.empty:
        lines.append("Round-based feature pruning was skipped or no CAD feature columns were available.")
    else:
        quality_cols = [
            col
            for col in [
                "round",
                "removed_features_count",
                "removed_feature",
                "remaining_features",
                "remaining_cad_features",
                "mean_r2",
                "mean_rmse",
                "mean_mae",
            ]
            if col in round_pruning_quality.columns
        ]
        lines.append(markdown_table(round_pruning_quality[quality_cols], max_rows=20))
        lines.append("Quality graph: `feature_ablation/round_based_pruning/round_based_pruning_quality_vs_removed_features.png`")
        lines.append("Quality CSV: `feature_ablation/round_based_pruning/round_based_pruning_quality_by_round.csv`")
    if not round_pruning_removed.empty:
        removed_cols = [
            col
            for col in [
                "round",
                "removed_feature",
                "feature_family",
                "normalized_gain_importance_mean",
                "mean_r2_before",
                "mean_r2_after",
                "mean_r2_delta",
            ]
            if col in round_pruning_removed.columns
        ]
        lines.append("")
        lines.append("Removed feature relevance:")
        lines.append(markdown_table(round_pruning_removed[removed_cols], max_rows=20))
        lines.append("Relevance CSV: `feature_ablation/round_based_pruning/round_based_pruning_removed_feature_relevance.csv`")
    lines.append("")

    if not strategy_comparison.empty:
        best_strategy = strategy_comparison.iloc[0]
        lines.append("## Recommendation")
        lines.append(
            f"Best observed strategy by sorted summary: `{best_strategy['ranking_strategy']}`. "
            "Use Top-k metrics before relying on Top-1. If Top-1 hit rate is weak but Top-3/Top-5 is strong, "
            "run the top candidates instead of a single recommendation."
        )
        lines.append("")

    lines.append("## Feature Importance")
    for target in config.targets:
        if target not in importance_outputs:
            continue
        lines.append(f"### {target} - gain top 15")
        lines.append(markdown_table(importance_outputs[target]["gain"], max_rows=15))
        lines.append("")

    lines.append("## Notes")
    lines.append("- No mesh_score or combined score is used.")
    lines.append("- Failed runs without quality values are excluded from the quality regressions.")
    lines.append("- GroupKFold keeps all runs from one geometry in the same fold.")
    lines.append("- Final recommendations are model predictions over observed parameter combinations.")
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> int:
    config = build_config(parse_args())
    dirs = make_output_dirs(config.output_dir)

    raw = load_training_csv(config)
    training = prepare_quality_training_data(raw, config.targets)
    feature_cols = select_feature_columns(training)
    if not feature_cols:
        raise ValueError("No valid model features found.")
    full_feature_cols = list(feature_cols)
    param_cols = available_parameter_columns(training)

    data_quality_summary = save_data_quality_outputs(raw, training, dirs, param_cols, config)
    atypical_audit = save_atypical_geometry_audit(raw, dirs)
    pd.DataFrame({"feature": full_feature_cols}).to_csv(
        dirs["model_metrics"] / "all_model_features_before_round_pruning.csv",
        index=False,
    )

    round_pruning_quality = pd.DataFrame()
    round_pruning_removed = pd.DataFrame()
    round_pruned_feature_cols = list(feature_cols)
    if not config.no_round_pruning:
        round_pruning_quality, round_pruning_removed, round_pruned_feature_cols = save_round_based_feature_pruning_outputs(
            training,
            feature_cols,
            config,
            dirs,
        )
        if config.apply_round_pruned_features and round_pruned_feature_cols:
            feature_cols = [col for col in round_pruned_feature_cols if col in training.columns]
            print(
                "Applying round-pruned feature set to final training: "
                f"{len(feature_cols)} of {len(full_feature_cols)} features"
            )

    pd.DataFrame({"feature": feature_cols}).to_csv(dirs["model_metrics"] / "used_model_features.csv", index=False)
    training.to_csv(dirs["model_metrics"] / "quality_training_dataset_used.csv", index=False)

    artifacts = run_groupkfold_models_and_rankings(training, feature_cols, config)

    regression_metrics_rows = []
    regression_metrics_by_fold = artifacts.ranking_metrics_by_fold.copy()
    for target, pred in artifacts.regression_predictions.items():
        pred.to_csv(dirs["model_metrics"] / f"prediction_results_{target}.csv", index=False)
        regression_metrics_rows.append(regression_metric_row(target, pred[target], pred["prediction"], fold="overall"))
        if not config.no_plots:
            save_regression_plots(pred, target, dirs["regression_plots"])
    regression_metrics = pd.DataFrame(regression_metrics_rows)
    regression_metrics.to_csv(dirs["model_metrics"] / "regression_metrics_summary.csv", index=False)
    regression_metrics_by_fold.to_csv(dirs["model_metrics"] / "regression_metrics_by_fold.csv", index=False)

    all_candidates = []
    all_per_geometry = []
    for strategy, cand in artifacts.ranking_candidates.items():
        if not cand.empty:
            all_candidates.append(cand)
            cand.to_csv(dirs["ranking_metrics"] / f"ranking_recommendations_all_candidates_{strategy}.csv", index=False)
        per = artifacts.ranking_per_geometry[strategy]
        if not per.empty:
            all_per_geometry.append(per)
    ranking_candidates_df = pd.concat(all_candidates, ignore_index=True) if all_candidates else pd.DataFrame()
    ranking_per_geometry_df = pd.concat(all_per_geometry, ignore_index=True) if all_per_geometry else pd.DataFrame()
    ranking_candidates_df.to_csv(dirs["ranking_metrics"] / "ranking_recommendations_all_candidates.csv", index=False)
    ranking_per_geometry_df.to_csv(dirs["ranking_metrics"] / "ranking_results_per_geometry.csv", index=False)

    ranking_by_fold = summarize_ranking_metrics(ranking_per_geometry_df, config.top_k)
    ranking_summary = aggregate_ranking_summary(ranking_per_geometry_df, config.top_k)
    ranking_by_fold.to_csv(dirs["ranking_metrics"] / "ranking_metrics_by_fold.csv", index=False)
    ranking_summary.to_csv(dirs["ranking_metrics"] / "ranking_metrics_summary.csv", index=False)
    ranking_summary.to_csv(dirs["ranking_metrics"] / "ranking_strategy_comparison.csv", index=False)

    feature_ablation_detail = pd.DataFrame()
    feature_ablation_ranking = pd.DataFrame()
    if not config.no_feature_ablation:
        feature_ablation_detail, feature_ablation_ranking = save_individual_feature_ablation_outputs(
            training,
            feature_cols,
            regression_metrics,
            ranking_summary,
            config,
            dirs,
        )

    models = fit_final_models(training, feature_cols, config)
    importance_outputs = save_interpretability_outputs(training, models, feature_cols, config, dirs)
    save_shap_outputs(training, models, feature_cols, importance_outputs, config, dirs)
    save_partial_dependence_outputs(training, models, feature_cols, importance_outputs, config, dirs)
    final_predictions = save_final_recommendations(training, models, feature_cols, param_cols, config, dirs)
    save_parameter_sensitivity_outputs(final_predictions, config, dirs)

    default_strategy = "configured_primary_secondary"
    save_error_analysis(ranking_per_geometry_df, artifacts.regression_predictions, default_strategy, dirs)
    report_path = write_report(
        config,
        data_quality_summary,
        atypical_audit,
        feature_cols,
        regression_metrics,
        ranking_summary,
        ranking_summary,
        round_pruning_quality,
        round_pruning_removed,
        importance_outputs,
        dirs,
    )

    run_summary = {
        "input_csv": str(config.input_csv),
        "output_dir": str(config.output_dir),
        "output_zip": str(config.output_dir.parent / f"{config.output_dir.name}.zip"),
        "targets": config.targets,
        "features_used": len(feature_cols),
        "training_rows": int(len(training)),
        "training_geometries": int(training["geometry_key"].nunique()),
        "ranking_primary_target": config.ranking_primary_target,
        "ranking_secondary_target": config.ranking_secondary_target,
        "near_optimal_tolerance": config.near_optimal_tolerance,
        "report": str(report_path),
        "atypical_geometry_audit": str(dirs["data_quality"] / "atypical_geometry_audit.csv"),
        "atypical_geometry_flagged": int((atypical_audit["suspicion_score"] > 0).sum()) if "suspicion_score" in atypical_audit.columns else 0,
        "round_pruning_quality": str(dirs["round_pruning"] / "round_based_pruning_quality_by_round.csv"),
        "round_pruning_removed_feature_relevance": str(dirs["round_pruning"] / "round_based_pruning_removed_feature_relevance.csv"),
        "round_pruning_features_removed": int(len(round_pruning_removed)) if not round_pruning_removed.empty else 0,
        "round_pruning_best_features": str(dirs["round_pruning"] / "round_based_pruning_best_features.csv"),
        "round_pruned_features_applied": bool(config.apply_round_pruned_features and not config.no_round_pruning),
        "features_before_round_pruning": len(full_feature_cols),
        "features_after_optional_round_pruning": len(feature_cols),
        "feature_ablation_ranking": str(dirs["feature_ablation"] / "individual_feature_ablation_ranking.csv"),
        "feature_ablation_features": int(len(feature_ablation_ranking)) if not feature_ablation_ranking.empty else 0,
    }
    run_summary_path = config.output_dir / "run_summary.json"
    run_summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    insights_index_path = write_insights_index(
        config,
        run_summary,
        regression_metrics,
        ranking_summary,
        round_pruning_quality,
        round_pruning_removed,
        feature_ablation_ranking,
        atypical_audit,
        dirs,
    )
    output_manifest_path = write_output_manifest(config.output_dir)
    run_summary["insights_index"] = str(insights_index_path)
    run_summary["output_manifest"] = str(output_manifest_path)
    run_summary_path.write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    write_output_manifest(config.output_dir)
    zip_path = make_zip_of_outputs(config.output_dir)
    download_started = download_zip_in_colab(zip_path, enabled=config.auto_colab_download)

    print("Mesher recommender training complete.")
    print(pd.DataFrame([run_summary]).to_string(index=False))
    print("Regression metrics:")
    print(regression_metrics.to_string(index=False))
    print("Ranking strategy comparison:")
    print(ranking_summary.to_string(index=False) if not ranking_summary.empty else "No ranking metrics.")
    if not round_pruning_removed.empty:
        print("Round-based pruning removed feature relevance:")
        print(
            round_pruning_removed[
                [
                    "round",
                    "removed_feature",
                    "feature_family",
                    "normalized_gain_importance_mean",
                    "mean_r2_before",
                    "mean_r2_after",
                    "mean_r2_delta",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )
    if not feature_ablation_ranking.empty:
        print("Individual CAD feature ablation ranking:")
        print(
            feature_ablation_ranking[
                [
                    "feature",
                    "feature_family",
                    "max_r2_loss",
                    "max_rmse_increase_pct",
                    "removal_risk_score",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )
    if not atypical_audit.empty:
        print("Atypical geometry audit top rows:")
        audit_cols = [
            col
            for col in [
                "file",
                "suspicion_score",
                "suspicion_flags",
                "ok_rows",
                "failed_rows",
                "failure_rate",
                "min_quality_max",
                "avg_quality_max",
            ]
            if col in atypical_audit.columns
        ]
        print(atypical_audit[audit_cols].head(15).to_string(index=False))
    print("Output:", config.output_dir)
    print("ZIP:", zip_path)
    if download_started:
        print("Colab download started for the ZIP with all insights.")
    return 0


if __name__ == "__main__":
    main()
