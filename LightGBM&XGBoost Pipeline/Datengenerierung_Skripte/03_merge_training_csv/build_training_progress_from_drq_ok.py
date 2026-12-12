#!/usr/bin/env python3
"""Build a Dr.Q training-progress CSV from OK Dr.Q rows and STEP features.

Inputs:
  1. mesh_quality_summary.csv from Dr.Q
  2. step_geometry_features.csv from analyze_step_features.py
  3. an existing training_progress_current.csv to reuse the column schema

The script writes one batch CSV and one combined CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def robust_norm(values: pd.Series) -> pd.Series:
    arr = pd.to_numeric(values, errors="coerce").fillna(0)
    finite = arr[np.isfinite(arr)]
    if finite.empty:
        return pd.Series(0.0, index=values.index)
    scale = float(np.percentile(finite, 95))
    if scale <= 0:
        return pd.Series(0.0, index=values.index)
    return (arr / scale).clip(lower=0)


def stable_hash(payload: object, prefix: str, length: int = 12) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return prefix + hashlib.sha256(encoded).hexdigest()[:length]


def file_name(value: object) -> str:
    name = Path(str(value)).name
    return name[:-4] + "step" if name.lower().endswith(".stp") else name


def file_sort_key(name: str) -> tuple[int, str]:
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else 0, name)


def choose_file_column(df: pd.DataFrame) -> str:
    for col in ("file", "geometry", "geometry_path"):
        if col in df.columns:
            return col
    candidates = [c for c in df.columns if "geom" in c.lower() or "file" in c.lower()]
    raise ValueError(f"No file/geometry column found. Candidates: {candidates}")


def select_rows(raw_all: pd.DataFrame, mode: str, min_ok_rows: int) -> tuple[pd.DataFrame, list[str], list[str]]:
    file_col = choose_file_column(raw_all)
    raw_all = raw_all.copy()
    raw_all["_file"] = raw_all[file_col].map(file_name)
    raw_all["_status"] = raw_all["status"].astype(str).str.lower()

    table = raw_all.pivot_table(index="_file", columns="_status", values=raw_all.columns[0], aggfunc="count", fill_value=0)
    table["total"] = table.sum(axis=1)
    ok_counts = table["ok"] if "ok" in table.columns else pd.Series(0, index=table.index)
    failed_counts = table["failed"] if "failed" in table.columns else pd.Series(0, index=table.index)

    if mode == "complete-ok":
        selected = table[(ok_counts >= min_ok_rows) & (failed_counts == 0)].index.astype(str).tolist()
    elif mode == "any-ok":
        selected = table[ok_counts > 0].index.astype(str).tolist()
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    selected = sorted(selected, key=file_sort_key)
    excluded = sorted(set(raw_all["_file"].astype(str)) - set(selected), key=file_sort_key)
    rows = raw_all[raw_all["_file"].isin(selected) & raw_all["_status"].eq("ok")].copy()
    rows["file"] = rows["_file"]
    return rows, selected, excluded


def candidate_map_from_previous(previous: pd.DataFrame) -> dict[tuple[float, int], str]:
    required = {"size_factor", "maximum_refinement", "candidate_id"}
    if not required.issubset(previous.columns):
        return {}

    ref = previous.dropna(subset=["size_factor", "maximum_refinement", "candidate_id"]).copy()
    if "file" in ref.columns and ref["file"].astype(str).eq("B5760.step").any():
        ref = ref[ref["file"].astype(str).eq("B5760.step")].copy()
    ref["size_factor_key"] = pd.to_numeric(ref["size_factor"], errors="coerce").round(12)
    ref["maximum_refinement_key"] = pd.to_numeric(ref["maximum_refinement"], errors="coerce").astype("Int64")
    ref = ref.dropna(subset=["size_factor_key", "maximum_refinement_key"])
    return (
        ref.drop_duplicates(["size_factor_key", "maximum_refinement_key"], keep="first")
        .set_index(["size_factor_key", "maximum_refinement_key"])["candidate_id"]
        .to_dict()
    )


def add_training_columns(raw: pd.DataFrame, previous: pd.DataFrame, step_dir: Path) -> pd.DataFrame:
    df = raw.copy()
    df["file_path"] = df["geometry_path"].astype(str) if "geometry_path" in df.columns else df["file"]
    df["step_file_exists"] = df["file"].map(lambda name: (step_dir / name).exists())

    numeric_cols = [
        "size_factor",
        "target_quality",
        "maximum_refinement",
        "refinement_angle_degrees",
        "min_quality",
        "avg_quality",
        "num_elements",
        "num_nodes",
        "runtime_seconds",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    df["maximum_refinement"] = df["maximum_refinement"].astype("Int64")

    cmap = candidate_map_from_previous(previous)
    size_key = df["size_factor"].round(12)
    refine_key = df["maximum_refinement"].astype("Int64")
    df["candidate_id"] = [
        cmap.get((sf, mr), stable_hash({"size_factor": sf, "maximum_refinement": int(mr)}, "drq_"))
        for sf, mr in zip(size_key, refine_key)
    ]
    df["run_id"] = [stable_hash({"file": f, "candidate_id": cid}, "drqrun_") for f, cid in zip(df["file"], df["candidate_id"])]
    df["is_standard_candidate"] = np.isclose(df["size_factor"].astype(float), 1.0) & (df["maximum_refinement"].astype(float) == 10.0)

    ars = df.get("automatic_refinement_status", pd.Series("", index=df.index)).astype(str).str.lower()
    df["automatic_refinement_requested"] = ars.eq("enabled")
    df["automatic_refinement_effective"] = ars.eq("enabled")
    df["automatic_refinement_enabled"] = ars.eq("enabled")
    df["drq_success"] = df["status"].astype(str).str.lower().eq("ok")
    df["mesh_success"] = df["drq_success"]
    df["runtime_sec"] = df["runtime_seconds"]
    df["aspect_quality_min"] = df["min_quality"]
    df["aspect_quality_mean"] = df["avg_quality"]
    df["failure_penalty"] = (~df["drq_success"].astype(bool)).astype(float)
    df["runtime_cost_norm"] = robust_norm(np.log1p(df["runtime_seconds"].fillna(0).clip(lower=0)))
    df["element_cost_norm"] = robust_norm(np.log1p(df["num_elements"].fillna(0).clip(lower=0)))
    df["node_cost_norm"] = robust_norm(np.log1p(df["num_nodes"].fillna(0).clip(lower=0)))
    df["mesh_score"] = (
        100.0 * df["drq_success"].astype(float)
        + 60.0 * df["min_quality"].fillna(0)
        + 25.0 * df["avg_quality"].fillna(0)
        - 2.0 * df["element_cost_norm"]
        - 1.0 * df["runtime_cost_norm"]
        - 100.0 * df["failure_penalty"]
    )

    file_stats = df.groupby("file", dropna=False)["mesh_score"].agg(observed_best_score="max", observed_worst_score="min").reset_index()
    std_scores = (
        df.loc[df["is_standard_candidate"]]
        .sort_values(["file", "mesh_score"], ascending=[True, False])
        .drop_duplicates("file")
        [["file", "mesh_score"]]
        .rename(columns={"mesh_score": "standard_baseline_score"})
    )
    file_stats = file_stats.merge(std_scores, on="file", how="left")
    file_stats["score_range_per_file"] = (file_stats["observed_best_score"] - file_stats["observed_worst_score"]).fillna(0.0)
    df = df.merge(file_stats, on="file", how="left")
    df["gap_to_observed_best"] = df["observed_best_score"] - df["mesh_score"]
    score_range = df["score_range_per_file"].fillna(0.0)
    df["relative_regret_to_best"] = np.where(
        score_range.abs() <= 1e-12,
        0.0,
        df["gap_to_observed_best"].clip(lower=0) / score_range.replace(0, np.nan),
    )
    df["relative_regret_to_best"] = pd.Series(df["relative_regret_to_best"], index=df.index).fillna(0.0).clip(lower=0.0)
    df["is_observed_best"] = df["gap_to_observed_best"].abs() <= 1e-12
    df["delta_vs_standard_baseline"] = df["mesh_score"] - df["standard_baseline_score"]
    df["relative_lift_vs_standard_baseline"] = df["delta_vs_standard_baseline"] / df["standard_baseline_score"].abs().clip(lower=1e-12)

    tol = np.maximum(0.05, 0.01 * df["observed_best_score"].abs().fillna(0))
    baseline_gap = df["observed_best_score"] - df["standard_baseline_score"]
    df["standard_is_observed_best"] = baseline_gap.abs() <= 1e-12
    df["standard_is_good_enough"] = baseline_gap <= tol
    df["has_improvement_opportunity"] = baseline_gap > tol
    df["is_better_than_standard"] = df["delta_vs_standard_baseline"] > tol

    df["rank_relevance"] = 0
    df.loc[df["relative_regret_to_best"] <= 0.20, "rank_relevance"] = 1
    df.loc[df["relative_regret_to_best"] <= 0.10, "rank_relevance"] = 2
    df.loc[df["relative_regret_to_best"] <= 0.05, "rank_relevance"] = 3
    df.loc[df["relative_regret_to_best"] <= 0.02, "rank_relevance"] = 4
    df.loc[df["relative_regret_to_best"] <= 0.00, "rank_relevance"] = 5
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drq-csv", required=True)
    parser.add_argument("--features-csv", required=True)
    parser.add_argument("--previous-training-csv", required=True)
    parser.add_argument("--step-dir", required=True)
    parser.add_argument("--batch-out", required=True)
    parser.add_argument("--combined-out", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--mode", choices=("complete-ok", "any-ok"), default="complete-ok")
    parser.add_argument("--min-ok-rows", type=int, default=9)
    args = parser.parse_args()

    drq_csv = Path(args.drq_csv)
    features_csv = Path(args.features_csv)
    previous_csv = Path(args.previous_training_csv)
    step_dir = Path(args.step_dir)
    batch_out = Path(args.batch_out)
    combined_out = Path(args.combined_out)
    manifest = Path(args.manifest) if args.manifest else batch_out.with_suffix(".manifest.json")

    raw_all = pd.read_csv(drq_csv)
    previous = pd.read_csv(previous_csv, low_memory=False)
    schema = list(previous.columns)
    selected_rows, selected_files, excluded_files = select_rows(raw_all, args.mode, args.min_ok_rows)
    batch = add_training_columns(selected_rows, previous, step_dir)

    features = pd.read_csv(features_csv)
    features["file"] = features["file"].map(file_name)
    prefixed_features = features.rename(columns={c: f"feature_{c}" for c in features.columns if c != "file"})
    batch = batch.merge(prefixed_features, on="file", how="left")

    missing_cols = {}
    for col in schema:
        if col not in batch.columns:
            missing_cols[col] = 0 if col.startswith("feature_") and col.endswith("_count") else np.nan
    if missing_cols:
        batch = pd.concat([batch, pd.DataFrame(missing_cols, index=batch.index)], axis=1)

    batch = batch[schema].copy()
    combined = pd.concat([batch, previous[schema]], ignore_index=True)

    batch_out.parent.mkdir(parents=True, exist_ok=True)
    combined_out.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    batch.to_csv(batch_out, index=False)
    combined.to_csv(combined_out, index=False)

    summary = {
        "drq_csv": str(drq_csv),
        "features_csv": str(features_csv),
        "previous_training_csv": str(previous_csv),
        "batch_out": str(batch_out),
        "combined_out": str(combined_out),
        "mode": args.mode,
        "rows_input": int(len(raw_all)),
        "rows_batch": int(len(batch)),
        "geometries_batch": int(batch["file"].nunique()),
        "rows_combined": int(len(combined)),
        "geometries_combined": int(combined["file"].nunique()),
        "missing_step_files": int((~batch["step_file_exists"].astype(bool)).sum()),
        "missing_feature_rows": int(batch["feature_status"].isna().sum()) if "feature_status" in batch.columns else None,
        "duplicate_file_candidate_batch": int(batch.duplicated(["file", "candidate_id"]).sum()),
        "duplicate_file_candidate_combined": int(combined.duplicated(["file", "candidate_id"]).sum()),
        "files_used": selected_files,
        "files_excluded": excluded_files,
    }
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
