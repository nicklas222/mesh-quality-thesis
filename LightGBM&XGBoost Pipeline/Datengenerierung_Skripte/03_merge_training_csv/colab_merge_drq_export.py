# Colab workflow: merge Dr.Q export with geometry features for LightGBM.
#
# Inputs:
#   1. mesh_quality_summary.csv from Dr.Q / RESS
#   2. geometry_features.csv or geometry_features.parquet from the feature pipeline
#   3. optional geometry_clusters.csv
#
# Output:
#   merged_drq_lightgbm_training.csv
#
# Dr.Q is treated as a black box here. This script only reads its CSV export.

# %% Imports and paths
import os
from pathlib import Path

import numpy as np
import pandas as pd


# In Colab, upload the input files into /content and set these paths.
DRQ_RESULTS_PATH = "/content/mesh_quality_summary.csv"
GEOMETRY_FEATURES_PATH = "/content/geometry_features.csv"
GEOMETRY_CLUSTERS_PATH = ""  # optional, e.g. "/content/geometry_clusters.csv"
OUTPUT_PATH = "/content/merged_drq_lightgbm_training.csv"


# Baseline parameter combination. This must exist for each geometry if you want
# target columns like standard_is_good_enough and has_improvement_opportunity.
STANDARD_DRQ_CANDIDATE = {
    "size_factor": 1.0,
    "target_quality": 0.3,
    "maximum_refinement": 10,
}


# Simple score for ranking parameter combinations per geometry.
# Higher is better.
SCORING_WEIGHTS = {
    "mesh_success": 100.0,
    "min_quality": 60.0,
    "avg_quality": 25.0,
    "element_cost_norm": -2.0,
    "runtime_cost_norm": -1.0,
    "failure_penalty": -100.0,
}


# When standard is within this tolerance of the best observed candidate,
# standard_is_good_enough becomes True.
STANDARD_GOOD_ENOUGH_ABS_TOL = 0.05
STANDARD_GOOD_ENOUGH_REL_TOL = 0.01
RANDOM_SEED = 42


# %% Helpers
def read_table(path):
    path = str(path)
    suffix = Path(path).suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported table format: {path}")


def robust_norm(values):
    arr = pd.to_numeric(values, errors="coerce").fillna(0)
    finite = arr[np.isfinite(arr)]
    if finite.empty:
        return pd.Series(0.0, index=values.index)
    scale = float(np.percentile(finite, 95))
    if scale <= 0:
        return pd.Series(0.0, index=values.index)
    return (arr / scale).clip(lower=0)


def short_id(prefix, *parts):
    import hashlib
    import json

    payload = json.dumps(parts, sort_keys=True, default=str).encode("utf-8")
    return prefix + hashlib.sha256(payload).hexdigest()[:12]


def file_name_from_row(row):
    if "geometry" in row and pd.notna(row["geometry"]) and str(row["geometry"]).strip():
        return Path(str(row["geometry"])).name
    return Path(str(row.get("geometry_path", ""))).name


def is_standard_candidate(row):
    try:
        return (
            np.isclose(float(row["size_factor"]), STANDARD_DRQ_CANDIDATE["size_factor"])
            and np.isclose(float(row["target_quality"]), STANDARD_DRQ_CANDIDATE["target_quality"])
            and int(float(row["maximum_refinement"])) == int(STANDARD_DRQ_CANDIDATE["maximum_refinement"])
        )
    except Exception:
        return False


def assign_group_splits(files, train_ratio=0.70, val_ratio=0.15, seed=RANDOM_SEED):
    unique_files = pd.Series(files.astype(str).unique())
    shuffled = unique_files.sample(frac=1.0, random_state=seed).tolist()
    n = len(shuffled)
    train_end = int(round(n * train_ratio))
    val_end = train_end + int(round(n * val_ratio))
    mapping = {}
    for name in shuffled[:train_end]:
        mapping[name] = "train"
    for name in shuffled[train_end:val_end]:
        mapping[name] = "val"
    for name in shuffled[val_end:]:
        mapping[name] = "test"
    if n == 1:
        mapping[shuffled[0]] = "train"
    return files.astype(str).map(mapping).fillna("train")


# %% Load Dr.Q export
drq_raw = read_table(DRQ_RESULTS_PATH)
print("Dr.Q rows:", len(drq_raw))
print("Dr.Q columns:", list(drq_raw.columns))


required_drq_columns = [
    "size_factor",
    "target_quality",
    "maximum_refinement",
    "min_quality",
    "avg_quality",
    "runtime_seconds",
    "status",
]
missing = [col for col in required_drq_columns if col not in drq_raw.columns]
if missing:
    raise ValueError(f"Dr.Q export is missing required columns: {missing}")


# Keep only real parameter runs. Rows like skipped_geometry without parameters
# stay useful for audit, but not for LightGBM training.
drq = drq_raw.copy()
drq["file"] = drq.apply(file_name_from_row, axis=1)
for col in ["size_factor", "target_quality", "maximum_refinement", "min_quality", "avg_quality", "num_elements", "num_nodes", "runtime_seconds"]:
    if col in drq.columns:
        drq[col] = pd.to_numeric(drq[col], errors="coerce")
    else:
        drq[col] = np.nan

drq = drq.dropna(subset=["file", "size_factor", "target_quality", "maximum_refinement"]).copy()
drq["maximum_refinement"] = drq["maximum_refinement"].astype(int)
drq["drq_success"] = drq["status"].astype(str).str.lower().eq("ok")
drq["mesh_success"] = drq["drq_success"]
drq["candidate_id"] = drq.apply(
    lambda row: short_id(
        "drq_",
        round(float(row["size_factor"]), 12),
        round(float(row["target_quality"]), 12),
        int(row["maximum_refinement"]),
    ),
    axis=1,
)
drq["run_id"] = drq.apply(lambda row: short_id("run_", row["file"], row["candidate_id"]), axis=1)
drq["is_standard_candidate"] = drq.apply(is_standard_candidate, axis=1)

print("Parameterized Dr.Q rows:", len(drq))
print("Files in Dr.Q export:", drq["file"].nunique())
print("Standard rows:", int(drq["is_standard_candidate"].sum()))


# %% Score Dr.Q runs
drq["failure_penalty"] = (~drq["drq_success"]).astype(float)
drq["element_cost_norm"] = robust_norm(np.log1p(drq["num_elements"].fillna(0).clip(lower=0)))
drq["runtime_cost_norm"] = robust_norm(np.log1p(drq["runtime_seconds"].fillna(0).clip(lower=0)))

drq["mesh_score"] = (
    SCORING_WEIGHTS["mesh_success"] * drq["drq_success"].astype(float)
    + SCORING_WEIGHTS["min_quality"] * drq["min_quality"].fillna(0)
    + SCORING_WEIGHTS["avg_quality"] * drq["avg_quality"].fillna(0)
    + SCORING_WEIGHTS["element_cost_norm"] * drq["element_cost_norm"]
    + SCORING_WEIGHTS["runtime_cost_norm"] * drq["runtime_cost_norm"]
    + SCORING_WEIGHTS["failure_penalty"] * drq["failure_penalty"]
)


# %% Per-file target columns for ranking/gate training
file_stats = (
    drq.groupby("file", dropna=False)["mesh_score"]
    .agg(observed_best_score="max", observed_worst_score="min")
    .reset_index()
)

standard_scores = (
    drq.loc[drq["is_standard_candidate"]]
    .sort_values(["file", "mesh_score"], ascending=[True, False])
    .drop_duplicates("file")
    [["file", "mesh_score"]]
    .rename(columns={"mesh_score": "standard_baseline_score"})
)

file_stats = file_stats.merge(standard_scores, on="file", how="left")
missing_standard = file_stats["standard_baseline_score"].isna()
if missing_standard.any():
    examples = file_stats.loc[missing_standard, "file"].head(10).tolist()
    raise ValueError(
        "The configured STANDARD_DRQ_CANDIDATE is missing for some files. "
        f"Examples: {examples}"
    )

file_stats["score_range_per_file"] = (
    file_stats["observed_best_score"] - file_stats["observed_worst_score"]
).fillna(0.0)

dataset = drq.merge(file_stats, on="file", how="left")
dataset["gap_to_observed_best"] = dataset["observed_best_score"] - dataset["mesh_score"]
score_range = dataset["score_range_per_file"].fillna(0.0)
dataset["relative_regret_to_best"] = np.where(
    score_range.abs() <= 1e-12,
    0.0,
    dataset["gap_to_observed_best"].clip(lower=0) / score_range.replace(0, np.nan),
)
dataset["relative_regret_to_best"] = dataset["relative_regret_to_best"].fillna(0.0).clip(lower=0.0)
dataset["is_observed_best"] = dataset["gap_to_observed_best"].abs() <= 1e-12
dataset["delta_vs_standard_baseline"] = dataset["mesh_score"] - dataset["standard_baseline_score"]
dataset["relative_lift_vs_standard_baseline"] = (
    dataset["delta_vs_standard_baseline"] / dataset["standard_baseline_score"].abs().clip(lower=1e-12)
)

tol = np.maximum(
    STANDARD_GOOD_ENOUGH_ABS_TOL,
    STANDARD_GOOD_ENOUGH_REL_TOL * dataset["observed_best_score"].abs().fillna(0),
)
baseline_gap = dataset["observed_best_score"] - dataset["standard_baseline_score"]
dataset["standard_is_good_enough"] = baseline_gap <= tol
dataset["has_improvement_opportunity"] = baseline_gap > tol
dataset["is_better_than_standard"] = dataset["delta_vs_standard_baseline"] > tol


# Optional LambdaRank-style relevance label: larger means better.
dataset["rank_relevance"] = 0
dataset.loc[dataset["relative_regret_to_best"] <= 0.20, "rank_relevance"] = 1
dataset.loc[dataset["relative_regret_to_best"] <= 0.10, "rank_relevance"] = 2
dataset.loc[dataset["relative_regret_to_best"] <= 0.05, "rank_relevance"] = 3
dataset.loc[dataset["relative_regret_to_best"] <= 0.02, "rank_relevance"] = 4
dataset.loc[dataset["relative_regret_to_best"] <= 0.00, "rank_relevance"] = 5


# %% Merge geometry features
geometry = read_table(GEOMETRY_FEATURES_PATH)
if "file" not in geometry.columns:
    raise ValueError("geometry_features must contain a 'file' column.")
geometry["file"] = geometry["file"].astype(str).map(lambda value: Path(value).name)

dataset = dataset.merge(geometry, on="file", how="left", suffixes=("", "_geometry"))

if GEOMETRY_CLUSTERS_PATH and os.path.exists(GEOMETRY_CLUSTERS_PATH):
    clusters = read_table(GEOMETRY_CLUSTERS_PATH)
    clusters["file"] = clusters["file"].astype(str).map(lambda value: Path(value).name)
    dataset = dataset.merge(clusters, on="file", how="left")

dataset["split"] = assign_group_splits(dataset["file"])

print("Merged dataset rows:", len(dataset))
print("Merged files:", dataset["file"].nunique())
print("Rows without geometry features:", int(dataset["file_size_bytes"].isna().sum()) if "file_size_bytes" in dataset.columns else "unknown")
print(dataset["split"].value_counts(dropna=False))


# %% Write output
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)
dataset.to_csv(OUTPUT_PATH, index=False)
print("Wrote:", OUTPUT_PATH)

try:
    from google.colab import files

    files.download(OUTPUT_PATH)
except Exception:
    pass
