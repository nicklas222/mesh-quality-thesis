"""Geometry clustering based on numeric feature columns."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import configured_path, resolve_path
from .geometry_features import NUMERIC_FEATURE_COLUMNS
from .io_utils import read_dataframe, write_dataframe

LOGGER = logging.getLogger(__name__)


def cluster_geometries(
    features_path: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Cluster geometries and export file-level cluster assignments."""
    features = read_dataframe(resolve_path(config, features_path))
    if features.empty:
        raise ValueError("geometry_features ist leer; Clustering kann nicht ausgeführt werden.")

    numeric_columns = [column for column in NUMERIC_FEATURE_COLUMNS if column in features.columns]
    if not numeric_columns:
        raise ValueError("Keine numerischen Geometriefeatures für Clustering gefunden.")
    n_clusters_cfg = int(config.get("clustering", {}).get("n_clusters", 20))
    n_clusters = max(1, min(n_clusters_cfg, len(features)))

    x = features[numeric_columns].replace([np.inf, -np.inf], np.nan)
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "cluster",
                MiniBatchKMeans(
                    n_clusters=n_clusters,
                    batch_size=int(config.get("clustering", {}).get("batch_size", 2048)),
                    max_iter=int(config.get("clustering", {}).get("max_iter", 100)),
                    random_state=int(config.get("random_seed", 42)),
                    n_init="auto",
                ),
            ),
        ]
    )
    labels = model.fit_predict(x)
    transformed = model[:-1].transform(x)
    centers = model.named_steps["cluster"].cluster_centers_
    distances = np.linalg.norm(transformed - centers[labels], axis=1)
    result = pd.DataFrame(
        {
            "file": features["file"].astype(str),
            "geometry_cluster": labels.astype(int),
            "cluster_distance": distances.astype(float),
        }
    )
    output = resolve_path(config, out_dir) / "geometry_clusters.csv"
    write_dataframe(result, output)
    LOGGER.info("Geometriecluster erzeugt: %s", output)
    return result


def cluster_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Cluster geometries using configured paths."""
    return cluster_geometries(
        configured_path(config, "processed_dir") / "geometry_features.parquet",
        configured_path(config, "processed_dir"),
        config,
    )
