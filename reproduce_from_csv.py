#!/usr/bin/env python3
"""Train and evaluate the thesis models from the archived CSV inputs.

Outputs are written to a new run directory, never to the archived study.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "LightGBM&XGBoost Pipeline/outputs/scale_invariance_corrected_20261006"
INPUT = ARCHIVE / "data/source_results/model_metrics"
TARGETS = ("min_quality", "avg_quality")
SETTINGS = ("size_factor", "maximum_refinement")


def load_inputs():
    data = pd.read_csv(INPUT / "quality_training_dataset_used.csv", low_memory=False)
    features = pd.read_csv(INPUT / "used_model_features.csv")["feature"].tolist()
    required = {"geometry_key", *TARGETS, *SETTINGS, *features}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if len(features) != 80 or len(set(features)) != 80:
        raise ValueError("The ordered feature list must contain 80 distinct entries.")
    if data["geometry_key"].isna().any() or data[list(TARGETS)].isna().any().any():
        raise ValueError("Missing geometry IDs or target values.")
    if len(data) != 4500 or data.geometry_key.nunique() != 500:
        raise ValueError("Expected the archived cohort of 500 geometries and 4500 rows.")
    if not data.groupby("geometry_key").size().eq(9).all() or data.duplicated(["geometry_key", *SETTINGS]).any():
        raise ValueError("Expected nine distinct settings for each geometry.")
    data.loc[:, features] = data.loc[:, features].replace([np.inf, -np.inf], np.nan)
    return data, features


def fixed_run(data, features, out):
    warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMRegressor was fitted with feature names")
    params = dict(objective="regression", metric="rmse", n_estimators=600,
                  learning_rate=0.03, num_leaves=31, max_depth=-1,
                  min_child_samples=20, min_split_gain=0.0, reg_alpha=0.0,
                  reg_lambda=0.0, colsample_bytree=0.9, subsample=0.9,
                  subsample_freq=0, max_bin=255, random_state=42, n_jobs=1, verbosity=-1)
    splits = GroupKFold(n_splits=10, shuffle=True, random_state=42)
    pred = data[["geometry_key", *SETTINGS, *TARGETS]].copy()
    pred["outer_fold"] = 0
    for target in TARGETS:
        pred["pred_" + target] = np.nan
    for fold, (tr, te) in enumerate(splits.split(data, groups=data.geometry_key), 1):
        print(f"  Fold {fold}/10: training two 600-tree models", flush=True)
        pred.iloc[te, pred.columns.get_loc("outer_fold")] = fold
        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(data.iloc[tr][features])
        x_test = imputer.transform(data.iloc[te][features])
        for target in TARGETS:
            model = lgb.LGBMRegressor(**params)
            model.fit(x_train, data.iloc[tr][target])
            pred.iloc[te, pred.columns.get_loc("pred_" + target)] = model.predict(x_test)
    if pred.filter(like="pred_").isna().any().any():
        raise RuntimeError("Not every observation received an out-of-fold prediction.")
    metrics = []
    for target in TARGETS:
        y, yhat = pred[target], pred["pred_" + target]
        metrics.append({"target": target, "R2": r2_score(y, yhat),
                        "RMSE": np.sqrt(mean_squared_error(y, yhat)),
                        "MAE": mean_absolute_error(y, yhat)})
    recommendations = []
    for geometry, group in pred.groupby("geometry_key", sort=True):
        selected = group.sort_values(["pred_min_quality", "pred_avg_quality"], ascending=False, kind="stable").iloc[0]
        best_row = group.sort_values(["min_quality", "avg_quality"], ascending=False, kind="stable").iloc[0]
        best = best_row.min_quality
        recommendations.append({"geometry_key": geometry, "observed_selected": selected.min_quality,
                                "observed_best": best, "regret": best - selected.min_quality,
                                "exact_top1": bool(selected.name == best_row.name),
                                "near_optimal_top1": bool(selected.min_quality >= best - 0.02 - 1e-12),
                                "size_factor": selected.size_factor,
                                "maximum_refinement": selected.maximum_refinement})
    rec = pd.DataFrame(recommendations)
    summary = {"method": "Fixed 600, grouped 10-fold out-of-fold evaluation",
               "regression": metrics, "exact_top1_min_quality": float(rec.exact_top1.mean()),
               "near_optimal_top1_min_quality": float(rec.near_optimal_top1.mean()),
               "mean_min_quality_regret": float(rec.regret.mean()), "rows": len(data),
               "geometries": int(data.geometry_key.nunique()), "features": len(features),
               "seed": 42}
    pred.to_csv(out / "out_of_fold_predictions.csv", index=False)
    rec.to_csv(out / "recommendations.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "regression_metrics.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, target in zip(axes, TARGETS):
        y, yhat = pred[target], pred["pred_" + target]
        ax.scatter(y, yhat, s=5, alpha=0.3)
        lo, hi = min(y.min(), yhat.min()), max(y.max(), yhat.max())
        ax.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        ax.set(title=target.replace("_", " "), xlabel="Observed quality", ylabel="Predicted quality")
    fig.tight_layout()
    fig.savefig(out / "predictions.png", dpi=160)
    plt.close(fig)
    print("\nPooled out-of-fold regression metrics:")
    print(pd.DataFrame(metrics).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"\nMinimum-quality ranking: exact Top-1 = {rec.exact_top1.mean():.2%}; near-optimal Top-1 = {rec.near_optimal_top1.mean():.2%}; mean regret = {rec.regret.mean():.5f}")


def optuna_run(out, nested_trials, final_trials):
    work = out / "optuna_run"
    source = work / "data/source_results/model_metrics"
    source.mkdir(parents=True)
    for name in ("quality_training_dataset_used.csv", "used_model_features.csv"):
        shutil.copy2(INPUT / name, source / name)
    script = work / "analysis/run_optuna_nested_evaluation.py"
    script.parent.mkdir()
    shutil.copy2(ARCHIVE / "analysis/run_optuna_nested_evaluation.py", script)
    command = [sys.executable, str(script), "--nested-trials", str(nested_trials), "--final-trials", str(final_trials)]
    print("Running the archived nested protocol in a new directory. This may take a long time.", flush=True)
    subprocess.run(command, check=True, cwd=work)
    audit = work / "analysis/derived/optuna_audit.json"
    results = json.loads(audit.read_text(encoding="utf-8"))
    print("\nPooled out-of-fold metrics:")
    print(pd.DataFrame(results["pooled_metrics"]).to_string(index=False))
    print("\nRecommendations:")
    print(json.dumps(results["recommendations"], indent=2))


def supplementary_runs(out, *, learning, pruning):
    """Run archived fixed-600 analyses in a separate, initially empty study."""
    work = out / "supplementary_study"
    source = work / "data/source_results/model_metrics"
    source.mkdir(parents=True)
    for name in ("quality_training_dataset_used.csv", "used_model_features.csv"):
        shutil.copy2(INPUT / name, source / name)
    # Historical path resolution searches parent folders for this marker.
    (out / "project_paths.json").write_text("{}\n", encoding="utf-8")
    for name in ("normalize_dataset.py", "runtime_paths.py", "retrain_learning_curves.py", "retrain_pruning.py"):
        shutil.copy2(ARCHIVE / name, work / name)
    shutil.copytree(ARCHIVE / "learning_curves/code", work / "learning_curves/code",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if learning:
        print("\nTraining learning curves (10 folds, 3 repetitions and 8 sizes).", flush=True)
        subprocess.run([sys.executable, str(work / "retrain_learning_curves.py")], cwd=work, check=True)
        subprocess.run([sys.executable, str(work / "learning_curves/code/analyse_learning_curves.py")], cwd=work, check=True)
        print("Learning curve results:", work / "learning_curves/results", flush=True)
    if pruning:
        print("\nTraining bidirectional feature pruning (5 folds).", flush=True)
        subprocess.run([sys.executable, str(work / "retrain_pruning.py")], cwd=work, check=True)
        metrics = work / "analysis/derived/bidirectional_pruning_metrics.csv"
        print(pd.read_csv(metrics).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fixed", "optuna", "learning", "pruning", "all"), default="fixed")
    parser.add_argument("--output", type=Path, help="New output directory (must not already exist)")
    parser.add_argument("--nested-trials", type=int, default=50)
    parser.add_argument("--final-trials", type=int, default=100)
    args = parser.parse_args()
    if args.nested_trials < 1 or args.final_trials < 1:
        parser.error("Trial counts must be positive.")
    print("1. Loading and checking the corrected CSV data and ordered feature list", flush=True)
    data, features = load_inputs()
    print(f"   {len(data)} observations, {data.geometry_key.nunique()} geometries, {len(features)} inputs", flush=True)
    out = args.output or ROOT / "reproduction_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    print(f"2. Running {args.mode} training and evaluation", flush=True)
    if args.mode == "fixed":
        fixed_run(data, features, out)
    if args.mode in ("optuna", "all"):
        optuna_run(out, args.nested_trials, args.final_trials)
    if args.mode in ("learning", "pruning", "all"):
        supplementary_runs(out, learning=args.mode in ("learning", "all"), pruning=args.mode in ("pruning", "all"))
    print(f"\n3. Results saved in: {out}", flush=True)


if __name__ == "__main__":
    main()
