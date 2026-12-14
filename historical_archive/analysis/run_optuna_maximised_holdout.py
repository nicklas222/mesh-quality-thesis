"""Maximised group-aware Optuna search with an untouched geometry holdout.

The split is performed once at geometry level.  Optuna sees only the 90 %
development partition; the remaining 10 % is used exactly once for the final
comparison.  Selected configurations are subsequently refitted, unchanged, on
all labelled geometries for deployment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

import run_optuna_nested_evaluation as core


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "databases" / "optuna_max"
DERIVED = OUT / "derived"
DB = OUT / "optuna_max_holdout_v1.db"
TEST_GEOMETRIES = 50
HOLDOUT_VERSION = 1

for directory in (OUT, DERIVED):
    directory.mkdir(parents=True, exist_ok=True)

# Reuse the audited objective and search implementation while isolating every
# output from the older nested-study artefacts.
core.OPTUNA_DIR = OUT
core.DERIVED = DERIVED
core.DB = DB


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trials",
        type=int,
        default=75,
        help="Initial sampled trials per target; fixed reference is additional.",
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=150,
        help="Adaptive ceiling when the inner-CV optimum is still improving.",
    )
    parser.add_argument(
        "--extension-window",
        type=int,
        default=15,
        help="Extend if the best sampled trial occurs in this final window.",
    )
    return parser.parse_args()


def split_by_geometry(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_GEOMETRIES,
        random_state=core.SEED,
    )
    development_idx, test_idx = next(
        splitter.split(data, groups=data["geometry_key"])
    )
    development = data.iloc[development_idx].copy()
    test = data.iloc[test_idx].copy()
    development_groups = set(development["geometry_key"])
    test_groups = set(test["geometry_key"])
    overlap = development_groups & test_groups
    if overlap:
        raise RuntimeError(f"Geometry leakage into holdout: {sorted(overlap)[:3]}")

    manifest = pd.concat(
        [
            pd.DataFrame(
                {
                    "geometry_key": sorted(development_groups),
                    "partition": "development",
                }
            ),
            pd.DataFrame(
                {
                    "geometry_key": sorted(test_groups),
                    "partition": "test",
                }
            ),
        ],
        ignore_index=True,
    )
    manifest.to_csv(OUT / "geometry_holdout_manifest.csv", index=False)
    return development, test, manifest


def should_extend(
    study: optuna.Study,
    initial_budget: int,
    maximum_budget: int,
    window: int,
) -> bool:
    if maximum_budget <= initial_budget:
        return False
    sampled_complete = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.user_attrs.get("origin") != "fixed_reference"
    ]
    if not sampled_complete:
        return False
    sampled_complete.sort(key=lambda trial: trial.number)
    recent_numbers = {
        trial.number for trial in sampled_complete[-max(1, window) :]
    }
    return study.best_trial.number in recent_numbers


def optimise_target(
    development: pd.DataFrame,
    features: list[str],
    target: str,
    target_index: int,
    initial_budget: int,
    maximum_budget: int,
    extension_window: int,
) -> optuna.Study:
    study_name = f"max_holdout_v{HOLDOUT_VERSION}_{target}"
    study = core.optimise_study(
        study_name,
        development,
        features,
        target,
        initial_budget,
        seed_offset=2_000 + target_index,
    )
    if should_extend(
        study,
        initial_budget,
        maximum_budget,
        extension_window,
    ):
        print(
            f"[{study_name}] best sampled trial is still in the final "
            f"{extension_window}; extending to {maximum_budget}",
            flush=True,
        )
        study = core.optimise_study(
            study_name,
            development,
            features,
            target,
            maximum_budget,
            seed_offset=2_000 + target_index,
        )
    return study


def fit_candidate_models(
    data: pd.DataFrame,
    features: list[str],
    configurations: dict[str, dict[str, object]],
) -> None:
    for target in core.TARGETS:
        config = dict(configurations[target])
        config.pop("cv_rmse_for_selection_only")
        n_estimators = int(config.pop("n_estimators"))
        pipeline = Pipeline(
            [
                ("imputer", core.SimpleImputer(strategy="median")),
                ("model", core.estimator(config, n_estimators)),
            ]
        )
        pipeline.fit(data[features], data[target])
        joblib.dump(pipeline, OUT / f"optuna_candidate_model_{target}.joblib")

        fixed_pipeline = Pipeline(
            [
                ("imputer", core.SimpleImputer(strategy="median")),
                ("model", core.estimator(core.FIXED_REFERENCE_PARAMS, 600)),
            ]
        )
        fixed_pipeline.fit(data[features], data[target])
        joblib.dump(
            fixed_pipeline,
            OUT / f"fixed_600_candidate_model_{target}.joblib",
        )


def bootstrap_differences(
    predictions: pd.DataFrame,
    fixed_recommendations: pd.DataFrame,
    optuna_recommendations: pd.DataFrame,
    iterations: int = 5_000,
) -> pd.DataFrame:
    """Paired geometry bootstrap; used for uncertainty, never for tuning."""
    rng = np.random.default_rng(core.SEED)
    groups = predictions["geometry_key"].unique()
    parts = [
        predictions[predictions["geometry_key"] == group] for group in groups
    ]
    rows: list[dict[str, object]] = []
    for target in core.TARGETS:
        counts = np.asarray([len(part) for part in parts], dtype=float)
        sums = np.asarray([part[target].sum() for part in parts], dtype=float)
        sums_squared = np.asarray(
            [(part[target] ** 2).sum() for part in parts], dtype=float
        )
        optuna_sse = np.asarray(
            [
                ((part[target] - part[f"pred_{target}"]) ** 2).sum()
                for part in parts
            ],
            dtype=float,
        )
        fixed_sse = np.asarray(
            [
                ((part[target] - part[f"fixed_pred_{target}"]) ** 2).sum()
                for part in parts
            ],
            dtype=float,
        )
        r2_differences: list[float] = []
        rmse_differences: list[float] = []
        for _ in range(iterations):
            sampled = rng.integers(0, len(groups), size=len(groups))
            weights = np.bincount(sampled, minlength=len(groups)).astype(float)
            n = float(weights @ counts)
            sst = float(weights @ sums_squared - (weights @ sums) ** 2 / n)
            tuned_error = float(weights @ optuna_sse)
            fixed_error = float(weights @ fixed_sse)
            r2_differences.append((fixed_error - tuned_error) / sst)
            rmse_differences.append(
                float(np.sqrt(tuned_error / n) - np.sqrt(fixed_error / n))
            )
        for metric, values in (
            ("r2_optuna_minus_fixed_600", r2_differences),
            ("rmse_optuna_minus_fixed_600", rmse_differences),
        ):
            array = np.asarray(values)
            rows.append(
                {
                    "target": target,
                    "metric": metric,
                    "bootstrap_mean": float(array.mean()),
                    "ci_low": float(np.quantile(array, 0.025)),
                    "ci_high": float(np.quantile(array, 0.975)),
                    "iterations": iterations,
                }
            )

    fixed = fixed_recommendations.set_index("geometry_key")
    tuned = optuna_recommendations.set_index("geometry_key")
    common = fixed.index.intersection(tuned.index).to_numpy()
    recommendation_values: dict[str, list[float]] = {
        "top1_rate_optuna_minus_fixed_600": [],
        "near_top1_rate_optuna_minus_fixed_600": [],
        "regret_optuna_minus_fixed_600": [],
    }
    for _ in range(iterations):
        sampled = rng.choice(common, size=len(common), replace=True)
        fixed_part = fixed.loc[sampled]
        tuned_part = tuned.loc[sampled]
        recommendation_values["top1_rate_optuna_minus_fixed_600"].append(
            float(tuned_part.top_1_hit.mean() - fixed_part.top_1_hit.mean())
        )
        recommendation_values[
            "near_top1_rate_optuna_minus_fixed_600"
        ].append(
            float(
                tuned_part.near_optimal_top_1_hit.mean()
                - fixed_part.near_optimal_top_1_hit.mean()
            )
        )
        recommendation_values["regret_optuna_minus_fixed_600"].append(
            float(
                tuned_part.min_quality_regret.mean()
                - fixed_part.min_quality_regret.mean()
            )
        )
    for metric, values in recommendation_values.items():
        array = np.asarray(values)
        rows.append(
            {
                "target": "recommendation",
                "metric": metric,
                "bootstrap_mean": float(array.mean()),
                "ci_low": float(np.quantile(array, 0.025)),
                "ci_high": float(np.quantile(array, 0.975)),
                "iterations": iterations,
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(DERIVED / "holdout_bootstrap_differences.csv", index=False)
    return result


def main() -> None:
    args = parse_args()
    if args.trials < 1 or args.max_trials < args.trials:
        raise ValueError("Require 1 <= --trials <= --max-trials.")
    optuna.logging.set_verbosity(optuna.logging.INFO)
    data, features = core.load_data()
    development, test, manifest = split_by_geometry(data)
    print(
        f"Loaded {data.geometry_key.nunique()} labelled geometries: "
        f"{development.geometry_key.nunique()} development, "
        f"{test.geometry_key.nunique()} untouched test.",
        flush=True,
    )

    predictions = test[
        ["geometry_key", "size_factor", "maximum_refinement", *core.TARGETS]
    ].copy()
    predictions["outer_fold"] = 1
    configurations: dict[str, dict[str, object]] = {}
    selection_rows: list[dict[str, object]] = []
    studies: list[optuna.Study] = []

    for target_index, target in enumerate(core.TARGETS):
        study = optimise_target(
            development,
            features,
            target,
            target_index,
            args.trials,
            args.max_trials,
            args.extension_window,
        )
        studies.append(study)
        params, n_estimators = core.resolved_params(study)
        reference = core.fixed_reference_trial(study)
        reference_params, reference_n_estimators = core.resolved_reference_params(
            study
        )

        predictions[f"pred_{target}"] = core.fit_predict(
            development,
            test,
            features,
            target,
            params,
            n_estimators,
        )
        predictions[f"fixed_pred_{target}"] = core.fit_fixed_predict(
            development,
            test,
            features,
            target,
        )
        predictions[f"cv_fixed_pred_{target}"] = core.fit_predict(
            development,
            test,
            features,
            target,
            reference_params,
            reference_n_estimators,
        )
        if study.best_trial.number == reference.number and not np.allclose(
            predictions[f"pred_{target}"],
            predictions[f"cv_fixed_pred_{target}"],
            rtol=1e-12,
            atol=1e-12,
        ):
            raise RuntimeError("Selected reference did not reproduce predictions.")

        configurations[target] = {
            "cv_rmse_for_selection_only": float(study.best_value),
            "n_estimators": n_estimators,
            **params,
        }
        sampled = [
            trial
            for trial in study.trials
            if trial.user_attrs.get("origin") != "fixed_reference"
            and trial.state
            in {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
        ]
        selection_rows.append(
            {
                "target": target,
                "sampled_trials": len(sampled),
                "completed_trials": sum(
                    trial.state == optuna.trial.TrialState.COMPLETE
                    for trial in sampled
                ),
                "pruned_trials": sum(
                    trial.state == optuna.trial.TrialState.PRUNED
                    for trial in sampled
                ),
                "best_trial": study.best_trial.number,
                "selected_reference": study.best_trial.number == reference.number,
                "best_inner_rmse": float(study.best_value),
                "reference_inner_rmse": float(reference.value),
                "inner_rmse_improvement": float(reference.value - study.best_value),
                "n_estimators": n_estimators,
                "reference_n_estimators": reference_n_estimators,
            }
        )

    predictions.to_csv(DERIVED / "holdout_predictions.csv", index=False)
    metrics_rows: list[dict[str, object]] = []
    for model_name, prefix in (
        ("fixed_600", "fixed_pred_"),
        ("fixed_cv_rounds", "cv_fixed_pred_"),
        ("optuna", "pred_"),
    ):
        for target in core.TARGETS:
            metrics_rows.append(
                {
                    "model": model_name,
                    "target": target,
                    **core.metric_values(
                        predictions[target].to_numpy(),
                        predictions[f"{prefix}{target}"].to_numpy(),
                    ),
                }
            )
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(DERIVED / "holdout_metrics.csv", index=False)

    recommendation_summary: dict[str, object] = {}
    recommendation_frames: dict[str, pd.DataFrame] = {}
    for name, prefix in (
        ("fixed_600", "fixed_pred_"),
        ("fixed_cv_rounds", "cv_fixed_pred_"),
        ("optuna", "pred_"),
    ):
        rows = core.recommendation_rows(predictions, prefix)
        recommendation_frames[name] = rows
        rows.to_csv(DERIVED / f"holdout_recommendations_{name}.csv", index=False)
        recommendation_summary[name] = core.recommendation_summary(rows)

    bootstrap = bootstrap_differences(
        predictions,
        recommendation_frames["fixed_600"],
        recommendation_frames["optuna"],
    )

    (OUT / "selected_configurations.json").write_text(
        json.dumps(configurations, indent=2), encoding="utf-8"
    )
    pd.DataFrame(selection_rows).to_csv(
        OUT / "selection_summary.csv", index=False
    )
    core.export_trial_tables(studies)
    fit_candidate_models(data, features, configurations)

    deployment_policy = {
        "status": "provisional_candidates_only",
        "primary_evidence": (
            "Use the separately generated ten-fold nested grouped OOF evaluation "
            "for model-family comparison."
        ),
        "holdout_status": (
            "The 50-geometry holdout has been inspected and is therefore consumed. "
            "It is retained as sensitivity evidence and must not select or confirm "
            "a final deployment winner."
        ),
        "primary_fair_comparator": "fixed parameters with CV-selected boosting rounds",
        "legacy_reference": (
            "fixed 600-tree configuration; its historical default status is "
            "documented, but independent preregistration cannot be proven"
        ),
        "conservative_fallback_if_required_before_external_validation": {
            "regression": {
                "min_quality": "fixed_600_candidate_model_min_quality.joblib",
                "avg_quality": "fixed_600_candidate_model_avg_quality.joblib",
            },
            "mesher_parameter_recommendation": {
                "min_quality": "fixed_600_candidate_model_min_quality.joblib",
                "avg_quality": "fixed_600_candidate_model_avg_quality.joblib",
            },
            "reason": (
                "Retain the historical reference conservatively until a new, "
                "temporally independent geometry batch confirms a replacement."
            ),
        },
        "optuna_candidates": {
            "min_quality": "optuna_candidate_model_min_quality.joblib",
            "avg_quality": "optuna_candidate_model_avg_quality.joblib",
        },
        "external_validation_required": True,
    }
    (OUT / "deployment_policy.json").write_text(
        json.dumps(deployment_policy, indent=2), encoding="utf-8"
    )

    audit = {
        "holdout_version": HOLDOUT_VERSION,
        "objective_protocol_version": core.STUDY_PROTOCOL_VERSION,
        "seed": core.SEED,
        "rows": len(data),
        "features": len(features),
        "geometries_total": int(data.geometry_key.nunique()),
        "geometries_development": int(development.geometry_key.nunique()),
        "geometries_test_untouched_during_optimisation": int(
            test.geometry_key.nunique()
        ),
        "test_fraction": TEST_GEOMETRIES / data.geometry_key.nunique(),
        "inner_folds": core.INNER_FOLDS,
        "initial_sampled_trials": args.trials,
        "adaptive_max_sampled_trials": args.max_trials,
        "selection": selection_rows,
        "holdout_metrics": metrics.to_dict(orient="records"),
        "holdout_recommendations": recommendation_summary,
        "bootstrap_differences": bootstrap.to_dict(orient="records"),
        "deployment_refit_geometries": int(data.geometry_key.nunique()),
        "test_used_for_optuna_hyperparameter_selection": False,
        "holdout_used_for_optuna_hyperparameter_selection": False,
        "holdout_consumed_by_model_comparison": True,
        "deployment_policy_selected_from_holdout": False,
        "primary_evidence": "ten-fold nested grouped out-of-fold evaluation",
        "primary_comparator": "fixed parameters with CV-selected boosting rounds",
        "legacy_reference_preregistered": False,
        "deployment_policy": deployment_policy,
        "split_manifest_rows": len(manifest),
    }
    (OUT / "audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("Maximised holdout optimisation and deployment refit completed.", flush=True)


if __name__ == "__main__":
    main()
