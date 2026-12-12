"""Candidate ranker based on LightGBM LambdaRank."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import ndcg_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ..config import configured_path, resolve_path
from ..geometry_features import NUMERIC_FEATURE_COLUMNS
from ..gmsh_sweep import PARAMETER_COLUMNS
from ..io_utils import read_dataframe, write_dataframe
from . import require_lightgbm

LOGGER = logging.getLogger(__name__)

CATEGORICAL_PARAMETER_COLUMNS = ["detectionMode"]
BOOLEAN_PARAMETER_COLUMNS = ["keepWireEdges", "optimize"]
NUMERIC_PARAMETER_COLUMNS = [
    "smallFeatureToleranceRelative",
    "meshSizeMinFactor",
    "meshSizeMaxFactor",
    "curvaturePoints",
]


def build_rank_relevance(relative_regret: pd.Series, config: dict[str, Any]) -> pd.Series:
    """Convert relative regret into integer ranking relevance."""
    eps = float(config.get("ranker", {}).get("eps", 1e-12))
    thresholds = config.get("ranker", {}).get(
        "relevance_thresholds",
        [[0.20, 1], [0.10, 2], [0.05, 3], [0.02, 4], [0.0, 5]],
    )
    regret = pd.to_numeric(relative_regret, errors="coerce").fillna(np.inf)
    relevance = pd.Series(0, index=relative_regret.index, dtype=int)
    for threshold, value in thresholds:
        relevance = relevance.mask(regret <= float(threshold) + eps, int(value))
    return relevance


def ranker_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature columns."""
    numeric = [column for column in NUMERIC_FEATURE_COLUMNS if column in df.columns]
    if "geometry_cluster" in df.columns:
        numeric.append("geometry_cluster")
    for column in NUMERIC_PARAMETER_COLUMNS:
        if column in df.columns:
            numeric.append(column)
    for column in BOOLEAN_PARAMETER_COLUMNS:
        if column in df.columns:
            df[column] = df[column].astype(bool).astype(int)
            numeric.append(column)
    categorical = [column for column in CATEGORICAL_PARAMETER_COLUMNS if column in df.columns]
    return numeric, categorical


def train_ranker(
    dataset_path: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train LightGBM ranker and export validation recommendations."""
    lgb = require_lightgbm()
    df = read_dataframe(resolve_path(config, dataset_path)).copy()
    if df.empty:
        raise ValueError("ml_dataset ist leer; Ranker kann nicht trainiert werden.")
    df["rank_relevance"] = build_rank_relevance(df["relative_regret_to_best"], config)
    numeric, categorical = ranker_feature_columns(df)
    features = numeric + categorical
    if not features:
        raise ValueError("Keine Ranker-Features gefunden.")

    train = _sort_for_ranker(df[df["split"] == "train"])
    val = _sort_for_ranker(df[df["split"] == "val"])
    test = _sort_for_ranker(df[df["split"] == "test"])
    if train.empty:
        raise ValueError("Kein Trainingssplit im Dataset.")
    if val.empty:
        val = train
    if test.empty:
        test = val

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    x_train = preprocessor.fit_transform(train[features])
    group_train = train.groupby("file", sort=False).size().to_numpy()
    model = lgb.LGBMRanker(random_state=int(config.get("random_seed", 42)), **config.get("ranker", {}).get("lightgbm", {}))
    model.fit(x_train, train["rank_relevance"].astype(int), group=group_train)

    reports = resolve_path(config, reports_dir)
    models = resolve_path(config, models_dir)
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "features": features,
        "numeric_features": numeric,
        "categorical_features": categorical,
    }
    joblib.dump(artifact, models / "ranker.joblib")

    prediction_frames = []
    metric_rows = []
    for split_name, split_df in [("val", val), ("test", test)]:
        pred = predict_ranker_scores(artifact, split_df)
        split_pred = split_df.copy()
        split_pred["ranker_score"] = pred
        prediction_frames.append(split_pred)
        metrics = ranker_metrics(split_pred)
        metrics["split"] = split_name
        metric_rows.append(metrics)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    write_dataframe(pd.DataFrame(metric_rows), reports / "ranker_metrics.csv")
    by_cluster = ranker_metrics_by_cluster(predictions[predictions["split"] == "val"])
    if not by_cluster.empty:
        write_dataframe(by_cluster, reports / "ranker_metrics_by_cluster.csv")
    write_dataframe(
        predictions[
            [
                "file",
                "split",
                "candidate_id",
                *[column for column in PARAMETER_COLUMNS if column in predictions.columns],
                "rank_relevance",
                "relative_regret_to_best",
                "is_observed_best",
                "is_better_than_standard",
                "ranker_score",
            ]
        ],
        reports / "ranker_predictions.csv",
    )
    topk = topk_recommendations(predictions[predictions["split"] == "val"], k=5)
    write_dataframe(topk, reports / "topk_recommendations_validation.csv")
    LOGGER.info("Ranker gespeichert: %s", models / "ranker.joblib")
    return artifact


def predict_ranker_scores(artifact: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Predict ranker scores with an artifact produced by train_ranker."""
    features = artifact["features"]
    transformed = artifact["preprocessor"].transform(df[features])
    return artifact["model"].predict(transformed)


def _sort_for_ranker(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    return df.sort_values(["file", "candidate_id"]).reset_index(drop=True)


def ranker_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute ranking metrics per file and average them."""
    grouped = df.groupby("file", sort=False)
    ndcg1: list[float] = []
    ndcg3: list[float] = []
    ndcg5: list[float] = []
    top1_best = []
    top3_best = []
    top5_best = []
    top1_regret = []
    top3_oracle_regret = []
    top5_oracle_regret = []
    top3_better_than_standard = []
    top5_better_than_standard = []
    for _, group in grouped:
        y_true = group["rank_relevance"].to_numpy(dtype=float)
        y_score = group["ranker_score"].to_numpy(dtype=float)
        if len(group) > 1:
            ndcg1.append(float(ndcg_score([y_true], [y_score], k=1)))
            ndcg3.append(float(ndcg_score([y_true], [y_score], k=min(3, len(group)))))
            ndcg5.append(float(ndcg_score([y_true], [y_score], k=min(5, len(group)))))
        ordered = group.sort_values("ranker_score", ascending=False)
        top1 = ordered.head(1)
        top3 = ordered.head(3)
        top5 = ordered.head(5)
        top1_best.append(bool(top1["is_observed_best"].any()))
        top3_best.append(bool(top3["is_observed_best"].any()))
        top5_best.append(bool(top5["is_observed_best"].any()))
        top1_regret.append(float(top1["gap_to_observed_best"].iloc[0]))
        top3_oracle_regret.append(float(top3["gap_to_observed_best"].min()))
        top5_oracle_regret.append(float(top5["gap_to_observed_best"].min()))
        top3_better_than_standard.append(bool(top3["is_better_than_standard"].any()))
        top5_better_than_standard.append(bool(top5["is_better_than_standard"].any()))

    return {
        "ndcg_at_1": _mean(ndcg1),
        "ndcg_at_3": _mean(ndcg3),
        "ndcg_at_5": _mean(ndcg5),
        "top1_observed_best_rate": _mean(top1_best),
        "top3_contains_observed_best_rate": _mean(top3_best),
        "top5_contains_observed_best_rate": _mean(top5_best),
        "mean_top1_regret_vs_observed_best": _mean(top1_regret),
        "median_top1_regret_vs_observed_best": _median(top1_regret),
        "mean_top3_oracle_regret_vs_observed_best": _mean(top3_oracle_regret),
        "median_top3_oracle_regret_vs_observed_best": _median(top3_oracle_regret),
        "mean_top5_oracle_regret_vs_observed_best": _mean(top5_oracle_regret),
        "top3_contains_solution_better_than_standard": _mean(top3_better_than_standard),
        "top5_contains_solution_better_than_standard": _mean(top5_better_than_standard),
    }


def topk_recommendations(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Return top-k candidates per file from a scored validation dataframe."""
    if df.empty:
        return pd.DataFrame()
    rows = []
    for file_name, group in df.groupby("file", sort=False):
        ordered = group.sort_values("ranker_score", ascending=False).head(k).copy()
        ordered["rank"] = np.arange(1, len(ordered) + 1)
        rows.append(ordered)
    return pd.concat(rows, ignore_index=True)


def ranker_metrics_by_cluster(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ranker metrics grouped by geometry cluster."""
    if df.empty or "geometry_cluster" not in df.columns:
        return pd.DataFrame()
    rows = []
    for cluster, group in df.groupby("geometry_cluster", dropna=False):
        metrics = ranker_metrics(group)
        metrics["geometry_cluster"] = cluster
        rows.append(metrics)
    return pd.DataFrame(rows)


def _mean(values: list[Any]) -> float:
    if not values:
        return np.nan
    return float(np.mean(np.asarray(values, dtype=float)))


def _median(values: list[Any]) -> float:
    if not values:
        return np.nan
    return float(np.median(np.asarray(values, dtype=float)))


def train_ranker_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Train ranker using configured paths."""
    return train_ranker(
        configured_path(config, "processed_dir") / "ml_dataset.parquet",
        configured_path(config, "models_dir"),
        configured_path(config, "reports_dir"),
        config,
    )
