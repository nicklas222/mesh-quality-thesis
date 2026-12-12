"""Matplotlib plots for reports."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .io_utils import read_dataframe

LOGGER = logging.getLogger(__name__)


def generate_plots(reports_dir: str | Path, config: dict[str, Any] | None = None) -> None:
    """Generate report plots when source CSVs are available."""
    reports = Path(reports_dir)
    _plot_gate_probability(reports)
    _plot_policy_regret(reports)
    _plot_runs_saved_vs_regret(reports)
    _plot_ranker_ndcg_by_cluster(reports)
    _plot_cluster_bars(reports, "missed_opportunity_rate", "missed_opportunity_by_cluster.png", "Missed Opportunity nach Cluster")
    _plot_cluster_bars(reports, "false_deviation_rate", "false_deviation_by_cluster.png", "False Deviation nach Cluster")
    _plot_top_parameters(reports)
    _plot_feature_importance(reports, "feature_importance_ranker.csv", "feature_importance_ranker.png", "Ranker Feature Importance")
    _plot_feature_importance(reports, "feature_importance_gate.csv", "feature_importance_gate.png", "Gate Feature Importance")


def _plot_gate_probability(reports: Path) -> None:
    path = reports / "standard_gate_predictions.csv"
    if not path.exists():
        return
    df = read_dataframe(path)
    if "p_standard_good_enough" not in df.columns:
        return
    plt.figure(figsize=(8, 5))
    df["p_standard_good_enough"].hist(bins=30)
    plt.xlabel("P(Standard gut genug)")
    plt.ylabel("Anzahl")
    plt.title("Gate-Wahrscheinlichkeiten")
    _save(reports / "gate_probability_histogram.png")


def _plot_policy_regret(reports: Path) -> None:
    file_rows = _load_bad_or_eval_rows(reports)
    if file_rows.empty or "policy_regret_vs_full_sweep" not in file_rows.columns:
        return
    plt.figure(figsize=(8, 5))
    file_rows["policy_regret_vs_full_sweep"].hist(bins=30)
    plt.xlabel("Policy-Regret")
    plt.ylabel("Dateien")
    plt.title("Policy-Regret Histogramm")
    _save(reports / "policy_regret_histogram.png")


def _plot_runs_saved_vs_regret(reports: Path) -> None:
    file_rows = _load_bad_or_eval_rows(reports)
    if file_rows.empty:
        return
    plt.figure(figsize=(8, 5))
    plt.scatter(file_rows["runs_saved_ratio"], file_rows["policy_regret_vs_full_sweep"], alpha=0.7)
    plt.xlabel("Runs saved ratio")
    plt.ylabel("Policy-Regret")
    plt.title("Einsparung vs. Regret")
    _save(reports / "runs_saved_vs_regret.png")


def _plot_cluster_bars(reports: Path, value: str, output_name: str, title: str) -> None:
    path = reports / "policy_evaluation_by_cluster.csv"
    if not path.exists():
        return
    df = read_dataframe(path)
    if df.empty or value not in df.columns or "geometry_cluster" not in df.columns:
        return
    plot_df = df.sort_values(value, ascending=False).head(20)
    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["geometry_cluster"].astype(str), plot_df[value])
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    _save(reports / output_name)


def _plot_ranker_ndcg_by_cluster(reports: Path) -> None:
    path = reports / "ranker_metrics_by_cluster.csv"
    if not path.exists():
        return
    df = read_dataframe(path)
    if df.empty or "ndcg_at_3" not in df.columns or "geometry_cluster" not in df.columns:
        return
    plot_df = df.sort_values("ndcg_at_3", ascending=True).head(20)
    plt.figure(figsize=(10, 5))
    plt.bar(plot_df["geometry_cluster"].astype(str), plot_df["ndcg_at_3"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("NDCG@3")
    plt.title("Ranker NDCG@3 nach Cluster")
    plt.tight_layout()
    _save(reports / "ranker_ndcg_by_cluster.png")


def _plot_top_parameters(reports: Path) -> None:
    path = reports / "policy_recommendations.csv"
    if not path.exists():
        return
    df = read_dataframe(path)
    if df.empty or "detectionMode" not in df.columns:
        return
    counts = df["detectionMode"].astype(str).value_counts().head(20)
    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar")
    plt.ylabel("Empfehlungen")
    plt.title("Top-Parameterverteilung")
    plt.tight_layout()
    _save(reports / "top_parameters_distribution.png")


def _plot_feature_importance(reports: Path, csv_name: str, output_name: str, title: str) -> None:
    path = reports / csv_name
    if not path.exists():
        return
    df = read_dataframe(path)
    if df.empty or not {"feature", "importance"}.issubset(df.columns):
        return
    plot_df = df.sort_values("importance", ascending=False).head(20).iloc[::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(plot_df["feature"].astype(str), plot_df["importance"])
    plt.title(title)
    plt.tight_layout()
    _save(reports / output_name)


def _load_bad_or_eval_rows(reports: Path) -> pd.DataFrame:
    file_eval = reports / "policy_file_evaluation.csv"
    if file_eval.exists():
        return read_dataframe(file_eval)
    bad = reports / "bad_cases.csv"
    if bad.exists():
        return read_dataframe(bad)
    evaluation = reports / "policy_evaluation.csv"
    if evaluation.exists():
        return read_dataframe(evaluation)
    return pd.DataFrame()


def _save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
    LOGGER.info("Plot geschrieben: %s", path)
