"""Offline policy evaluation against observed full sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import configured_path, resolve_path
from .io_utils import read_dataframe, write_dataframe
from .models.policy import add_model_predictions, build_policy_recommendations


def evaluate_policy(
    dataset_path: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    config: dict[str, Any],
    splits: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Evaluate policy recommendations on validation/test data."""
    df = read_dataframe(resolve_path(config, dataset_path)).copy()
    if splits is None:
        splits = ["val", "test"]
    eval_df = df[df["split"].isin(splits)].copy()
    if eval_df.empty:
        eval_df = df.copy()
    eval_df = add_model_predictions(eval_df, models_dir, config)
    recommendations = build_policy_recommendations(eval_df, config, models_dir=models_dir)

    file_rows = _file_level_evaluation(eval_df, recommendations, config)
    summary = pd.DataFrame([_summary_metrics(file_rows)])
    by_cluster = _group_metrics(file_rows, "geometry_cluster")
    by_size_bin = _group_metrics(_add_size_bins(file_rows), "geometry_size_bin")
    bad_cases = _bad_cases(file_rows, config)

    reports = resolve_path(config, reports_dir)
    write_dataframe(summary, reports / "policy_evaluation.csv")
    write_dataframe(file_rows, reports / "policy_file_evaluation.csv")
    write_dataframe(by_cluster, reports / "policy_evaluation_by_cluster.csv")
    write_dataframe(by_size_bin, reports / "policy_evaluation_by_geometry_size_bin.csv")
    write_dataframe(bad_cases, reports / "bad_cases.csv")
    write_dataframe(recommendations, reports / "policy_recommendations.csv")
    return {
        "summary": summary,
        "by_cluster": by_cluster,
        "by_size_bin": by_size_bin,
        "bad_cases": bad_cases,
        "recommendations": recommendations,
        "file_rows": file_rows,
    }


def _file_level_evaluation(df: pd.DataFrame, recommendations: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for file_name, group in df.groupby("file", sort=False):
        rec = recommendations[recommendations["file"] == file_name]
        selected_ids = set(rec["candidate_id"].astype(str))
        selected = group[group["candidate_id"].astype(str).isin(selected_ids)]
        if selected.empty:
            selected = group.head(1)
        observed_best = float(pd.to_numeric(group["mesh_score"], errors="coerce").max())
        observed_worst = float(pd.to_numeric(group["mesh_score"], errors="coerce").min())
        if "is_standard_candidate" in group.columns:
            standard_rows = group[group["is_standard_candidate"].astype(bool)]
        else:
            standard_rows = group[group["standard_baseline_score"] == group["mesh_score"]]
        standard_score = float(group["standard_baseline_score"].iloc[0])
        policy_best = float(pd.to_numeric(selected["mesh_score"], errors="coerce").max())
        policy_regret = observed_best - policy_best
        full_runs = int(group["candidate_id"].nunique())
        policy_runs = int(len(selected_ids))
        recommendation_policy = str(rec["recommended_policy"].iloc[0]) if not rec.empty else "unknown"
        has_improvement = bool(group["has_improvement_opportunity"].iloc[0])
        standard_good = bool(group["standard_is_good_enough"].iloc[0])
        failure_risk = float(pd.to_numeric(rec.get("predicted_failure_probability", np.nan), errors="coerce").mean()) if not rec.empty else np.nan
        score_range = max(observed_best - observed_worst, 0.0)
        rel_tol = float(config.get("evaluation", {}).get("within_best_rel_tol", 0.01))
        abs_tol = float(config.get("evaluation", {}).get("within_best_abs_tol", 0.05))
        within_rel = policy_regret <= rel_tol * max(abs(observed_best), 1e-12)
        rows.append(
            {
                "file": file_name,
                "geometry_cluster": group.get("geometry_cluster", pd.Series([-1])).iloc[0],
                "file_size_bytes": group.get("file_size_bytes", pd.Series([np.nan])).iloc[0],
                "full_sweep_runs": full_runs,
                "policy_runs": policy_runs,
                "runs_saved": full_runs - policy_runs,
                "runs_saved_ratio": 1.0 - policy_runs / max(full_runs, 1),
                "recommended_policy": recommendation_policy,
                "observed_best_score": observed_best,
                "standard_baseline_score": standard_score,
                "policy_best_score": policy_best,
                "policy_regret_vs_full_sweep": policy_regret,
                "relative_policy_regret": 0.0 if score_range <= 1e-12 else policy_regret / score_range,
                "policy_matches_full_sweep_best": policy_regret <= 1e-12,
                "policy_within_abs_tol_of_best": policy_regret <= abs_tol,
                "policy_within_rel_tol_of_best": within_rel,
                "standard_is_good_enough": standard_good,
                "has_improvement_opportunity": has_improvement,
                "false_deviation": policy_runs > 1 and standard_good,
                "missed_opportunity": recommendation_policy == "standard_only" and has_improvement,
                "regret_when_standard_good_enough": policy_regret if standard_good else np.nan,
                "regret_when_improvement_possible": policy_regret if has_improvement else np.nan,
                "lift_when_improvement_possible": observed_best - standard_score if has_improvement else np.nan,
                "policy_beats_standard_when_improvement_possible": (policy_best > standard_score) if has_improvement else np.nan,
                "policy_worse_than_standard": policy_best < standard_score - 1e-12,
                "failure_risk_mean": failure_risk,
                "top3_oracle_regret_vs_observed_best": _topk_oracle_regret(group, rec, observed_best, k=3),
            }
        )
    return pd.DataFrame(rows)


def _topk_oracle_regret(group: pd.DataFrame, rec: pd.DataFrame, observed_best: float, k: int) -> float:
    if rec.empty:
        return np.nan
    top = rec.sort_values("recommended_candidate_rank").head(k + 1)
    selected_ids = set(top["candidate_id"].astype(str))
    selected = group[group["candidate_id"].astype(str).isin(selected_ids)]
    if selected.empty:
        return np.nan
    return float(observed_best - pd.to_numeric(selected["mesh_score"], errors="coerce").max())


def _summary_metrics(file_rows: pd.DataFrame) -> dict[str, Any]:
    full_runs = float(file_rows["full_sweep_runs"].sum())
    policy_runs = float(file_rows["policy_runs"].sum())
    return {
        "files": int(len(file_rows)),
        "total_candidates_available": int(full_runs),
        "mean_candidates_available_per_file": _mean(file_rows["full_sweep_runs"]),
        "mean_policy_runs_per_file": _mean(file_rows["policy_runs"]),
        "runs_saved_absolute": int(full_runs - policy_runs),
        "runs_saved_ratio": 1.0 - policy_runs / max(full_runs, 1.0),
        "policy_best_score_mean": _mean(file_rows["policy_best_score"]),
        "full_sweep_best_score_mean": _mean(file_rows["observed_best_score"]),
        "mean_policy_regret_vs_full_sweep": _mean(file_rows["policy_regret_vs_full_sweep"]),
        "median_policy_regret_vs_full_sweep": _median(file_rows["policy_regret_vs_full_sweep"]),
        "p95_policy_regret_vs_full_sweep": _percentile(file_rows["policy_regret_vs_full_sweep"], 95),
        "top3_oracle_regret_vs_observed_best": _mean(file_rows["top3_oracle_regret_vs_observed_best"]),
        "share_policy_matches_full_sweep_best": _mean_bool(file_rows["policy_matches_full_sweep_best"]),
        "share_policy_within_abs_tol_of_best": _mean_bool(file_rows["policy_within_abs_tol_of_best"]),
        "share_policy_within_rel_tol_of_best": _mean_bool(file_rows["policy_within_rel_tol_of_best"]),
        "share_standard_is_good_enough": _mean_bool(file_rows["standard_is_good_enough"]),
        "share_has_improvement_opportunity": _mean_bool(file_rows["has_improvement_opportunity"]),
        "false_deviation_rate": _mean_bool(file_rows["false_deviation"]),
        "missed_opportunity_rate": _mean_bool(file_rows["missed_opportunity"]),
        "mean_regret_when_standard_good_enough": _mean(file_rows["regret_when_standard_good_enough"]),
        "mean_regret_when_improvement_possible": _mean(file_rows["regret_when_improvement_possible"]),
        "mean_lift_when_improvement_possible": _mean(file_rows["lift_when_improvement_possible"]),
        "share_policy_beats_standard_when_improvement_possible": _mean_bool(file_rows["policy_beats_standard_when_improvement_possible"]),
        "share_policy_worse_than_standard": _mean_bool(file_rows["policy_worse_than_standard"]),
        "failure_risk_mean": _mean(file_rows["failure_risk_mean"]),
    }


def _group_metrics(file_rows: pd.DataFrame, group_column: str) -> pd.DataFrame:
    if file_rows.empty or group_column not in file_rows.columns:
        return pd.DataFrame()
    rows = []
    for value, group in file_rows.groupby(group_column, dropna=False):
        metrics = _summary_metrics(group)
        metrics[group_column] = value
        rows.append(metrics)
    return pd.DataFrame(rows)


def _add_size_bins(file_rows: pd.DataFrame) -> pd.DataFrame:
    result = file_rows.copy()
    if "file_size_bytes" not in result.columns or result["file_size_bytes"].notna().sum() < 2:
        result["geometry_size_bin"] = "unknown"
        return result
    try:
        result["geometry_size_bin"] = pd.qcut(result["file_size_bytes"], q=min(4, result["file_size_bytes"].nunique()), duplicates="drop").astype(str)
    except ValueError:
        result["geometry_size_bin"] = "unknown"
    return result


def _bad_cases(file_rows: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    if file_rows.empty:
        return file_rows
    threshold = file_rows["policy_regret_vs_full_sweep"].quantile(
        float(config.get("evaluation", {}).get("bad_case_regret_quantile", 0.90))
    )
    mask = (
        (file_rows["policy_regret_vs_full_sweep"] >= threshold)
        | file_rows["missed_opportunity"].astype(bool)
        | file_rows["false_deviation"].astype(bool)
        | file_rows["policy_worse_than_standard"].astype(bool)
    )
    return file_rows[mask].sort_values("policy_regret_vs_full_sweep", ascending=False)


def _mean(values: pd.Series) -> float:
    series = pd.to_numeric(values, errors="coerce").dropna()
    return float(series.mean()) if not series.empty else np.nan


def _median(values: pd.Series) -> float:
    series = pd.to_numeric(values, errors="coerce").dropna()
    return float(series.median()) if not series.empty else np.nan


def _percentile(values: pd.Series, percentile: float) -> float:
    series = pd.to_numeric(values, errors="coerce").dropna()
    return float(np.percentile(series, percentile)) if not series.empty else np.nan


def _mean_bool(values: pd.Series) -> float:
    series = values.dropna().astype(bool)
    return float(series.mean()) if not series.empty else np.nan


def evaluate_policy_from_config(config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Evaluate policy using configured paths."""
    return evaluate_policy(
        configured_path(config, "processed_dir") / "ml_dataset.parquet",
        configured_path(config, "models_dir"),
        configured_path(config, "reports_dir"),
        config,
    )
