"""Standard gate model: predict whether the default Gmsh setup is good enough."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from ..config import configured_path, resolve_path
from ..geometry_features import NUMERIC_FEATURE_COLUMNS
from ..io_utils import read_dataframe, write_dataframe
from . import require_lightgbm

LOGGER = logging.getLogger(__name__)


def gate_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return geometry-only feature columns for the standard gate."""
    columns = [column for column in NUMERIC_FEATURE_COLUMNS if column in df.columns]
    if "geometry_cluster" in df.columns:
        columns.append("geometry_cluster")
    return columns


def train_standard_gate(
    dataset_path: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train and evaluate the standard gate."""
    lgb = require_lightgbm()
    df = read_dataframe(resolve_path(config, dataset_path))
    file_df = df.sort_values("file").drop_duplicates("file").copy()
    features = gate_feature_columns(file_df)
    if not features:
        raise ValueError("Keine Gate-Features im Dataset gefunden.")
    target = "standard_is_good_enough"
    if file_df[target].nunique(dropna=True) < 2:
        raise ValueError(
            "Standard-Gate benötigt mindestens zwei Klassen in standard_is_good_enough. "
            "Erzeuge mehr Sweeps oder prüfe die Toleranzen."
        )

    train = file_df[file_df["split"] == "train"]
    val = file_df[file_df["split"] == "val"]
    test = file_df[file_df["split"] == "test"]
    if val.empty:
        val = train
    if test.empty:
        test = val

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", lgb.LGBMClassifier(random_state=int(config.get("random_seed", 42)), **config.get("gate", {}).get("lightgbm", {}))),
        ]
    )
    model.fit(train[features], train[target].astype(int))

    val_proba = _predict_good_probability(model, val[features])
    best_threshold = find_best_threshold(
        val[target].astype(bool).to_numpy(),
        val["has_improvement_opportunity"].astype(bool).to_numpy(),
        val_proba,
        config,
    )

    prediction_frames = []
    metrics_rows = []
    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        if split_df.empty:
            continue
        proba = _predict_good_probability(model, split_df[features])
        pred = proba >= best_threshold
        metrics = binary_gate_metrics(
            split_df[target].astype(bool).to_numpy(),
            split_df["has_improvement_opportunity"].astype(bool).to_numpy(),
            pred,
            proba,
        )
        metrics["split"] = split_name
        metrics["best_threshold"] = best_threshold
        metrics_rows.append(metrics)
        prediction_frames.append(
            pd.DataFrame(
                {
                    "file": split_df["file"].values,
                    "split": split_name,
                    "standard_is_good_enough": split_df[target].astype(bool).values,
                    "has_improvement_opportunity": split_df["has_improvement_opportunity"].astype(bool).values,
                    "p_standard_good_enough": proba,
                    "pred_standard_good_enough": pred,
                }
            )
        )

    calibration = calibration_bins(val[target].astype(bool).to_numpy(), val_proba)
    reports = resolve_path(config, reports_dir)
    models = resolve_path(config, models_dir)
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "features": features,
        "best_threshold": best_threshold,
        "config": {"gate": config.get("gate", {})},
    }
    joblib.dump(artifact, models / "standard_gate.joblib")
    write_dataframe(pd.DataFrame(metrics_rows), reports / "standard_gate_metrics.csv")
    write_dataframe(pd.concat(prediction_frames, ignore_index=True), reports / "standard_gate_predictions.csv")
    write_dataframe(calibration, reports / "standard_gate_calibration.csv")
    (reports / "standard_gate_metadata.json").write_text(
        json.dumps({"features": features, "best_threshold": best_threshold}, indent=2),
        encoding="utf-8",
    )
    LOGGER.info("Standard-Gate gespeichert: %s", models / "standard_gate.joblib")
    return artifact


def _predict_good_probability(model: Any, x: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(x)
    if proba.shape[1] == 1:
        return np.ones(len(x), dtype=float) * float(model.classes_[0])
    classes = list(model.classes_)
    positive_index = classes.index(1) if 1 in classes else -1
    return proba[:, positive_index]


def find_best_threshold(
    y_good: np.ndarray,
    has_improvement: np.ndarray,
    probabilities: np.ndarray,
    config: dict[str, Any],
) -> float:
    """Search a decision threshold by policy cost."""
    thresholds = np.linspace(0.05, 0.95, 181)
    best_threshold = float(config.get("gate", {}).get("fallback_threshold", 0.8))
    best_cost = float("inf")
    false_weight = float(config.get("gate", {}).get("cost_false_deviation", 1.0))
    miss_weight = float(config.get("gate", {}).get("cost_missed_opportunity", 3.0))
    for threshold in thresholds:
        pred_good = probabilities >= threshold
        false_deviation = np.mean((~pred_good) & y_good) if len(y_good) else 0.0
        missed = np.mean(pred_good & has_improvement) if len(y_good) else 0.0
        cost = false_weight * false_deviation + miss_weight * missed
        if cost < best_cost:
            best_cost = float(cost)
            best_threshold = float(threshold)
    return best_threshold


def binary_gate_metrics(
    y_good: np.ndarray,
    has_improvement: np.ndarray,
    pred_good: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    """Compute standard gate metrics."""
    y = y_good.astype(int)
    pred = pred_good.astype(int)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred) if len(np.unique(y)) > 1 else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "false_deviation_rate": float(np.mean((~pred_good) & y_good)),
        "missed_opportunity_rate": float(np.mean(pred_good & has_improvement)),
    }
    try:
        metrics["roc_auc"] = roc_auc_score(y, probabilities)
    except ValueError:
        metrics["roc_auc"] = np.nan
    return metrics


def calibration_bins(y_good: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Return simple calibration bins."""
    df = pd.DataFrame({"y": y_good.astype(float), "p": probabilities})
    df["bin"] = pd.cut(df["p"], bins=np.linspace(0, 1, bins + 1), include_lowest=True)
    return (
        df.groupby("bin", observed=False)
        .agg(count=("y", "size"), predicted_probability_mean=("p", "mean"), observed_good_rate=("y", "mean"))
        .reset_index()
        .assign(bin=lambda x: x["bin"].astype(str))
    )


def train_gate_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Train gate using configured paths."""
    return train_standard_gate(
        configured_path(config, "processed_dir") / "ml_dataset.parquet",
        configured_path(config, "models_dir"),
        configured_path(config, "reports_dir"),
        config,
    )
