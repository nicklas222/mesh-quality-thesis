"""Auxiliary models for risk, runtime, element count and expected lift."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from ..config import configured_path, resolve_path
from ..geometry_features import NUMERIC_FEATURE_COLUMNS
from ..io_utils import read_dataframe, write_dataframe
from . import require_lightgbm
from .ranker import BOOLEAN_PARAMETER_COLUMNS, CATEGORICAL_PARAMETER_COLUMNS, NUMERIC_PARAMETER_COLUMNS

LOGGER = logging.getLogger(__name__)


def auxiliary_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return feature columns for auxiliary models."""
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


def train_auxiliary_models(
    dataset_path: str | Path,
    models_dir: str | Path,
    reports_dir: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Train optional auxiliary models."""
    lgb = require_lightgbm()
    df = read_dataframe(resolve_path(config, dataset_path)).copy()
    if df.empty:
        raise ValueError("ml_dataset ist leer; Zusatzmodelle können nicht trainiert werden.")
    numeric, categorical = auxiliary_feature_columns(df)
    features = numeric + categorical
    if not features:
        raise ValueError("Keine Zusatzmodell-Features gefunden.")

    train = df[df["split"] == "train"].copy()
    eval_df = df[df["split"].isin(["val", "test"])].copy()
    if eval_df.empty:
        eval_df = train.copy()

    models = resolve_path(config, models_dir)
    reports = resolve_path(config, reports_dir)
    models.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    artifacts: dict[str, Any] = {}
    metrics_rows: list[dict[str, Any]] = []
    specs = [
        ("failure_model", "classifier", _failure_target(df), "predicted_failure_probability"),
        ("runtime_model", "regressor", np.log1p(pd.to_numeric(df["runtime_sec"], errors="coerce").fillna(0).clip(lower=0)), "predicted_runtime_sec"),
        ("element_count_model", "regressor", np.log1p(pd.to_numeric(df["element_count"], errors="coerce").fillna(0).clip(lower=0)), "predicted_element_count"),
        ("lift_model", "regressor", pd.to_numeric(df["delta_vs_standard_baseline"], errors="coerce").fillna(0), "predicted_delta_vs_standard_baseline"),
    ]
    for name, kind, target_all, prediction_column in specs:
        target = pd.Series(target_all, index=df.index)
        train_target = target.loc[train.index]
        eval_target = target.loc[eval_df.index]
        try:
            artifact, metrics = _train_one(
                lgb,
                name,
                kind,
                train,
                train_target,
                eval_df,
                eval_target,
                features,
                numeric,
                categorical,
                config,
            )
            artifact["prediction_column"] = prediction_column
            joblib.dump(artifact, models / f"{name}.joblib")
            artifacts[name] = artifact
            metrics_rows.append(metrics)
        except Exception as exc:  # noqa: BLE001 - optional model
            LOGGER.warning("Zusatzmodell übersprungen (%s): %s", name, exc)
            metrics_rows.append({"model": name, "status": "skipped", "error": f"{type(exc).__name__}: {exc}"})

    write_dataframe(pd.DataFrame(metrics_rows), reports / "auxiliary_metrics.csv")
    return artifacts


def _failure_target(df: pd.DataFrame) -> pd.Series:
    gmsh_success = df.get("gmsh_success", False)
    mesh_success = df.get("mesh_success", False)
    return (~(pd.Series(gmsh_success).fillna(False).astype(bool) & pd.Series(mesh_success).fillna(False).astype(bool))).astype(int)


def _train_one(
    lgb: Any,
    name: str,
    kind: str,
    train: pd.DataFrame,
    train_target: pd.Series,
    eval_df: pd.DataFrame,
    eval_target: pd.Series,
    features: list[str],
    numeric: list[str],
    categorical: list[str],
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    x_train = preprocessor.fit_transform(train[features])
    x_eval = preprocessor.transform(eval_df[features])
    if kind == "classifier":
        if train_target.nunique(dropna=True) < 2:
            raise ValueError("Classifier-Ziel enthält nur eine Klasse.")
        model = lgb.LGBMClassifier(
            random_state=int(config.get("random_seed", 42)),
            **config.get("auxiliary", {}).get("lightgbm_classifier", {}),
        )
        model.fit(x_train, train_target.astype(int))
        proba = model.predict_proba(x_eval)[:, 1]
        pred = proba >= 0.5
        metrics = {
            "model": name,
            "status": "trained",
            "accuracy": accuracy_score(eval_target.astype(int), pred.astype(int)),
            "roc_auc": _safe_auc(eval_target.astype(int), proba),
        }
    else:
        model = lgb.LGBMRegressor(
            random_state=int(config.get("random_seed", 42)),
            **config.get("auxiliary", {}).get("lightgbm_regressor", {}),
        )
        model.fit(x_train, train_target.astype(float))
        pred = model.predict(x_eval)
        metrics = {
            "model": name,
            "status": "trained",
            "mae": mean_absolute_error(eval_target.astype(float), pred),
            "rmse": mean_squared_error(eval_target.astype(float), pred, squared=False),
        }
    artifact = {
        "kind": kind,
        "preprocessor": preprocessor,
        "model": model,
        "features": features,
        "numeric_features": numeric,
        "categorical_features": categorical,
    }
    return artifact, metrics


def _safe_auc(y_true: pd.Series, proba: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, proba))
    except ValueError:
        return np.nan


def predict_auxiliary(artifact: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Predict with an auxiliary model artifact."""
    x = artifact["preprocessor"].transform(df[artifact["features"]])
    if artifact["kind"] == "classifier":
        return artifact["model"].predict_proba(x)[:, 1]
    pred = artifact["model"].predict(x)
    column = artifact.get("prediction_column", "")
    if column in {"predicted_runtime_sec", "predicted_element_count"}:
        return np.expm1(pred).clip(min=0)
    return pred


def train_auxiliary_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Train auxiliary models using configured paths."""
    return train_auxiliary_models(
        configured_path(config, "processed_dir") / "ml_dataset.parquet",
        configured_path(config, "models_dir"),
        configured_path(config, "reports_dir"),
        config,
    )
