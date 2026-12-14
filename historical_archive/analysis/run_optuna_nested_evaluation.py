"""Nested group-aware Optuna optimisation for the thesis models.

The outer ten-fold split estimates performance on unseen geometries.  Optuna
only sees the respective outer training partition and evaluates trials through
an inner three-fold GroupKFold.  Two additional full-data studies determine the
deployable configurations used for descriptive interpretation and diagnostics;
their scores are not reported as generalisation estimates.

The SQLite storage makes all studies resumable.  Re-running the script with a
larger trial budget adds only the missing trials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from optuna.importance import get_param_importances
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source_results"
DERIVED = ROOT / "results" / "derived"
OPTUNA_DIR = ROOT / "databases" / "optuna"
FIGURES = ROOT / "results" / "figures"

# Increment this whenever the objective, search space, data protocol, or trial
# budget semantics change.  Reusing an Optuna study after such a change mixes
# incomparable objective values and can silently select the wrong trial.
STUDY_PROTOCOL_VERSION = 3
DB = OPTUNA_DIR / f"optuna_studies_v{STUDY_PROTOCOL_VERSION}.db"

TARGETS = ("min_quality", "avg_quality")
PARAMETERS = ("size_factor", "maximum_refinement")
SEED = 42
OUTER_FOLDS = 10
INNER_FOLDS = 3
MAX_ESTIMATORS = 1400
EARLY_STOPPING_ROUNDS = 50
PARALLEL_TRIALS = 2

FIXED_REFERENCE_PARAMS: dict[str, object] = {
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "min_split_gain": 0.0,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
    "colsample_bytree": 0.9,
    "subsample": 0.9,
    "subsample_freq": 0,
    "max_bin": 255,
}
ENQUEUED_REFERENCE_PARAMS = {
    **FIXED_REFERENCE_PARAMS,
    # The log-scaled Optuna distributions cannot contain exact zeros.  These
    # values are numerically equivalent to the unregularised fixed reference.
    "reg_alpha": 1e-8,
    "reg_lambda": 1e-8,
}

NAVY = "#26384A"
BLUE = "#56728C"
SLATE = "#7A8793"
ORANGE = "#A9653A"
GREEN = "#4F766C"

for directory in (DERIVED, OPTUNA_DIR, FIGURES):
    directory.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--nested-trials",
        type=int,
        default=50,
        help="TPE-sampled trials per nested study; the fixed reference is additional.",
    )
    parser.add_argument(
        "--final-trials",
        type=int,
        default=100,
        help="TPE-sampled trials per deployment study; the fixed reference is additional.",
    )
    return parser.parse_args()


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def load_data() -> tuple[pd.DataFrame, list[str]]:
    train = pd.read_csv(
        SOURCE / "model_metrics" / "quality_training_dataset_used.csv",
        low_memory=False,
    )
    features = (
        pd.read_csv(SOURCE / "model_metrics" / "used_model_features.csv")["feature"]
        .astype(str)
        .tolist()
    )
    train.loc[:, features] = train.loc[:, features].replace(
        [np.inf, -np.inf], np.nan
    )
    return train, features


def suggest_params(trial: optuna.Trial) -> dict[str, object]:
    """Focused search space based on the clean first-pass diagnostics."""
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.015, 0.08, log=True
        ),
        "num_leaves": trial.suggest_int("num_leaves", 12, 64, log=True),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 6, 8, 12]),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
        # The first pass showed that the former uniform [0, 0.20] range spent
        # most trials on severely underfitting values.  A categorical near-zero
        # grid both contains the exact reference and resolves the useful range.
        "min_split_gain": trial.suggest_categorical(
            "min_split_gain",
            [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2, 2e-2, 5e-2],
        ),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 1.0, log=True),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.70, 1.00
        ),
        "subsample": trial.suggest_float("subsample", 0.75, 1.00),
        "subsample_freq": trial.suggest_categorical("subsample_freq", [0, 1]),
        "max_bin": trial.suggest_categorical("max_bin", [127, 255]),
    }


def estimator(params: dict[str, object], n_estimators: int) -> lgb.LGBMRegressor:
    params = dict(params)
    subsample_freq = int(params.pop("subsample_freq", 1))
    return lgb.LGBMRegressor(
        objective="regression",
        metric="rmse",
        n_estimators=int(n_estimators),
        subsample_freq=subsample_freq,
        random_state=SEED,
        # Benchmark on the target machine: one LightGBM thread is faster for
        # this small tabular dataset, while two Optuna trials can run in parallel.
        n_jobs=1,
        verbosity=-1,
        **params,
    )


def objective_factory(
    data: pd.DataFrame,
    features: list[str],
    target: str,
) -> callable:
    x = data[features]
    y = data[target].to_numpy(dtype=float)
    groups = data["geometry_key"].to_numpy()
    splitter = GroupKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED,
    )
    prepared_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for train_idx, valid_idx in splitter.split(x, y, groups):
        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(x.iloc[train_idx]).astype(
            np.float32, copy=False
        )
        x_valid = imputer.transform(x.iloc[valid_idx]).astype(
            np.float32, copy=False
        )
        prepared_folds.append(
            (x_train, y[train_idx], x_valid, y[valid_idx])
        )

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        fold_rmse: list[float] = []
        best_iterations: list[int] = []
        for inner_fold, (x_train, y_train, x_valid, y_valid) in enumerate(
            prepared_folds, start=1
        ):
            regressor = estimator(params, MAX_ESTIMATORS)
            regressor.fit(
                x_train,
                y_train,
                eval_set=[(x_valid, y_valid)],
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            prediction = regressor.predict(
                x_valid, num_iteration=regressor.best_iteration_
            )
            fold_rmse.append(
                float(math.sqrt(mean_squared_error(y_valid, prediction)))
            )
            best_iterations.append(int(regressor.best_iteration_))
            trial.report(float(np.mean(fold_rmse)), step=inner_fold)
            if inner_fold >= 2 and trial.should_prune():
                raise optuna.TrialPruned(
                    f"Pruned after {inner_fold}/{INNER_FOLDS} inner folds."
                )

        trial.set_user_attr(
            "mean_best_iteration", int(round(float(np.mean(best_iterations))))
        )
        trial.set_user_attr("fold_rmse", fold_rmse)
        return float(np.mean(fold_rmse))

    return objective


def storage_url() -> str:
    return f"sqlite:///{DB.as_posix()}"


def study_signature(
    data: pd.DataFrame,
    features: list[str],
    target: str,
) -> str:
    """Fingerprint the exact data and protocol seen by an Optuna study."""
    columns = list(dict.fromkeys(["geometry_key", target, *features]))
    row_hashes = pd.util.hash_pandas_object(
        data.loc[:, columns], index=True
    ).to_numpy()
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "protocol_version": STUDY_PROTOCOL_VERSION,
                "target": target,
                "features": features,
                "rows": len(data),
                "inner_folds": INNER_FOLDS,
                "max_estimators": MAX_ESTIMATORS,
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def fixed_reference_trial(study: optuna.Study) -> optuna.trial.FrozenTrial:
    references = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
        and trial.user_attrs.get("origin") == "fixed_reference"
    ]
    if len(references) != 1:
        raise RuntimeError(
            f"{study.study_name} contains {len(references)} completed fixed "
            "reference trials; expected exactly one."
        )
    return references[0]


def optimise_study(
    study_name: str,
    data: pd.DataFrame,
    features: list[str],
    target: str,
    budget: int,
    seed_offset: int,
) -> optuna.Study:
    # A resumed seeded sampler otherwise starts its random stream from the
    # beginning again.  Offset it by the stored trial count to avoid wasting a
    # small budget on exact duplicate startup trials after a process restart.
    try:
        previous = optuna.load_study(
            study_name=study_name,
            storage=storage_url(),
        )
        resume_offset = len(previous.trials)
    except KeyError:
        resume_offset = 0
    sampler = optuna.samplers.TPESampler(
        seed=SEED + seed_offset + 1_000_003 * resume_offset,
        n_startup_trials=min(10, budget),
        multivariate=True,
        constant_liar=True,
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=min(10, budget),
        n_warmup_steps=2,
    )
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        storage=storage_url(),
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner,
    )
    signature = study_signature(data, features, target)
    stored_signature = study.user_attrs.get("protocol_signature")
    if stored_signature is not None and stored_signature != signature:
        raise RuntimeError(
            f"Stored study {study_name!r} was created for different data or "
            "a different objective. Increment STUDY_PROTOCOL_VERSION before "
            "continuing."
        )
    study.set_user_attr("protocol_version", STUDY_PROTOCOL_VERSION)
    study.set_user_attr("protocol_signature", signature)

    references = [
        trial
        for trial in study.trials
        if trial.user_attrs.get("origin") == "fixed_reference"
    ]
    if not references:
        study.enqueue_trial(
            ENQUEUED_REFERENCE_PARAMS,
            user_attrs={"origin": "fixed_reference"},
        )
    elif len(references) > 1:
        raise RuntimeError(
            f"{study_name} contains more than one fixed reference trial."
        )

    terminal_states = {
        optuna.trial.TrialState.COMPLETE,
        optuna.trial.TrialState.PRUNED,
    }
    finished_sampled = sum(
        trial.state in terminal_states
        and trial.user_attrs.get("origin") != "fixed_reference"
        for trial in study.trials
    )
    complete_reference = any(
        trial.state == optuna.trial.TrialState.COMPLETE
        and trial.user_attrs.get("origin") == "fixed_reference"
        for trial in study.trials
    )
    remaining_sampled = max(0, budget - finished_sampled)
    objective = objective_factory(data, features, target)
    if not complete_reference:
        print(
            f"[{study_name}] evaluating the fixed reference before parallel search",
            flush=True,
        )
        # SQLite-backed WAITING trials can be claimed twice when several worker
        # threads start simultaneously.  Complete the sole enqueued reference
        # serially, then parallelise only newly sampled trials.
        study.optimize(
            objective,
            n_trials=1,
            n_jobs=1,
            gc_after_trial=True,
            show_progress_bar=False,
        )

    if remaining_sampled:
        print(
            f"[{study_name}] running {remaining_sampled} sampled trials "
            f"({finished_sampled}/{budget} sampled finished)",
            flush=True,
        )
        study.optimize(
            objective,
            n_trials=remaining_sampled,
            n_jobs=PARALLEL_TRIALS,
            gc_after_trial=True,
            show_progress_bar=False,
        )
    elif complete_reference:
        print(
            f"[{study_name}] already complete "
            f"({finished_sampled} sampled + 1 fixed reference)",
            flush=True,
        )

    fixed_reference_trial(study)
    final_sampled = sum(
        trial.state in terminal_states
        and trial.user_attrs.get("origin") != "fixed_reference"
        for trial in study.trials
    )
    if final_sampled < budget:
        raise RuntimeError(
            f"{study_name} finished only {final_sampled}/{budget} sampled trials."
        )
    return study


def resolved_params(study: optuna.Study) -> tuple[dict[str, object], int]:
    params = dict(study.best_trial.params)
    # Trials created before row-subsampling frequency entered the explicit
    # search used the estimator default of one; record that effective value.
    params.setdefault("subsample_freq", 1)
    n_estimators = int(study.best_trial.user_attrs["mean_best_iteration"])
    return params, max(20, n_estimators)


def resolved_reference_params(
    study: optuna.Study,
) -> tuple[dict[str, object], int]:
    trial = fixed_reference_trial(study)
    params = dict(trial.params)
    params.setdefault("subsample_freq", 1)
    n_estimators = int(trial.user_attrs["mean_best_iteration"])
    return params, max(20, n_estimators)


def fit_predict(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: list[str],
    target: str,
    params: dict[str, object],
    n_estimators: int,
) -> np.ndarray:
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(train[features])
    x_valid = imputer.transform(valid[features])
    regressor = estimator(params, n_estimators)
    regressor.fit(x_train, train[target].to_numpy(dtype=float))
    return regressor.predict(x_valid)


def fit_fixed_predict(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: list[str],
    target: str,
) -> np.ndarray:
    return fit_predict(
        train, valid, features, target, FIXED_REFERENCE_PARAMS, 600
    )


def metric_values(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "median_ae": float(median_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
        "pearson": float(pearsonr(y_true, y_pred).statistic),
    }


def nested_evaluation(
    train: pd.DataFrame,
    features: list[str],
    trial_budget: int,
) -> tuple[pd.DataFrame, pd.DataFrame, list[optuna.Study]]:
    outer = GroupKFold(
        n_splits=OUTER_FOLDS,
        shuffle=True,
        random_state=SEED,
    )
    split_indices = list(outer.split(train, groups=train["geometry_key"]))
    prediction = train[
        ["geometry_key", "size_factor", "maximum_refinement", *TARGETS]
    ].copy()
    prediction["outer_fold"] = 0
    for target in TARGETS:
        prediction[f"pred_{target}"] = np.nan
        prediction[f"fixed_pred_{target}"] = np.nan
        prediction[f"cv_fixed_pred_{target}"] = np.nan

    best_rows: list[dict[str, object]] = []
    studies: list[optuna.Study] = []
    for outer_fold, (train_idx, valid_idx) in enumerate(split_indices, start=1):
        outer_train = train.iloc[train_idx].copy()
        outer_valid = train.iloc[valid_idx].copy()
        prediction.loc[prediction.index[valid_idx], "outer_fold"] = outer_fold
        for target_index, target in enumerate(TARGETS):
            study_name = f"nested_{target}_outer_{outer_fold}"
            study = optimise_study(
                study_name,
                outer_train,
                features,
                target,
                trial_budget,
                seed_offset=100 * outer_fold + target_index,
            )
            studies.append(study)
            params, n_estimators = resolved_params(study)
            reference_trial = fixed_reference_trial(study)
            reference_params, reference_n_estimators = resolved_reference_params(study)
            tuned_prediction = fit_predict(
                outer_train,
                outer_valid,
                features,
                target,
                params,
                n_estimators,
            )
            fixed_prediction = fit_fixed_predict(
                outer_train, outer_valid, features, target
            )
            cv_fixed_prediction = fit_predict(
                outer_train,
                outer_valid,
                features,
                target,
                reference_params,
                reference_n_estimators,
            )
            selected_reference = study.best_trial.number == reference_trial.number
            if selected_reference and not np.allclose(
                tuned_prediction,
                cv_fixed_prediction,
                rtol=1e-12,
                atol=1e-12,
            ):
                raise RuntimeError(
                    "Selecting the fixed reference did not reproduce its outer-fold "
                    "predictions."
                )
            prediction.loc[
                prediction.index[valid_idx], f"pred_{target}"
            ] = tuned_prediction
            prediction.loc[
                prediction.index[valid_idx], f"fixed_pred_{target}"
            ] = fixed_prediction
            prediction.loc[
                prediction.index[valid_idx], f"cv_fixed_pred_{target}"
            ] = cv_fixed_prediction
            best_rows.append(
                {
                    "target": target,
                    "outer_fold": outer_fold,
                    "inner_rmse": float(study.best_value),
                    "reference_inner_rmse": float(reference_trial.value),
                    "inner_rmse_improvement_over_reference": float(
                        reference_trial.value - study.best_value
                    ),
                    "n_estimators": n_estimators,
                    "reference_n_estimators": reference_n_estimators,
                    "selected_reference": selected_reference,
                    **params,
                }
            )
            print(
                f"outer fold {outer_fold}, {target}: "
                f"inner RMSE={study.best_value:.5f}, trees={n_estimators}",
                flush=True,
            )

    if prediction[[f"pred_{t}" for t in TARGETS]].isna().any().any():
        raise RuntimeError("Nested evaluation left missing out-of-fold predictions.")
    prediction.to_csv(DERIVED / "optuna_nested_oof_predictions.csv", index=False)
    best = pd.DataFrame(best_rows)
    best.to_csv(OPTUNA_DIR / "nested_best_by_outer_fold.csv", index=False)
    return prediction, best, studies


def regression_tables(prediction: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for model_name, prefix in (
        ("fixed", "fixed_pred_"),
        ("fixed_cv_rounds", "cv_fixed_pred_"),
        ("optuna", "pred_"),
    ):
        for target in TARGETS:
            pooled_rows.append(
                {
                    "model": model_name,
                    "target": target,
                    **metric_values(
                        prediction[target].to_numpy(),
                        prediction[f"{prefix}{target}"].to_numpy(),
                    ),
                }
            )
            for fold, part in prediction.groupby("outer_fold"):
                fold_rows.append(
                    {
                        "model": model_name,
                        "target": target,
                        "outer_fold": int(fold),
                        **metric_values(
                            part[target].to_numpy(),
                            part[f"{prefix}{target}"].to_numpy(),
                        ),
                    }
                )
    pooled = pd.DataFrame(pooled_rows)
    folds = pd.DataFrame(fold_rows)
    pooled.to_csv(DERIVED / "optuna_regression_metrics_pooled.csv", index=False)
    folds.to_csv(DERIVED / "optuna_regression_metrics_by_fold.csv", index=False)
    return pooled, folds


def recommendation_rows(
    prediction: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    group_sizes = prediction.groupby("geometry_key").size()
    complete = set(group_sizes[group_sizes == 9].index)
    rows: list[dict[str, object]] = []
    for geometry_key, candidates in prediction.groupby("geometry_key"):
        if geometry_key not in complete:
            continue
        observed = candidates.sort_values(
            ["min_quality", "avg_quality"], ascending=False, kind="stable"
        )
        ranked = candidates.sort_values(
            [f"{prefix}min_quality", f"{prefix}avg_quality"],
            ascending=False,
            kind="stable",
        )
        best = observed.iloc[0]
        top = ranked.iloc[0]
        top_indices = ranked.index.to_numpy()
        observed_indices = observed.index.to_numpy()
        actual_rank = int(np.where(observed_indices == top.name)[0][0] + 1)
        result: dict[str, object] = {
            "geometry_key": geometry_key,
            "outer_fold": int(candidates["outer_fold"].iloc[0]),
            "reciprocal_rank": 1.0 / actual_rank,
            "min_quality_regret": float(best.min_quality - top.min_quality),
        }
        for k in (1, 3, 5):
            selected = candidates.loc[top_indices[:k]]
            result[f"top_{k}_hit"] = float(best.name in top_indices[:k])
            result[f"near_optimal_top_{k}_hit"] = float(
                selected["min_quality"].max()
                >= float(best.min_quality) - 0.02 - 1e-12
            )
        rows.append(result)
    return pd.DataFrame(rows)


def recommendation_summary(rows: pd.DataFrame) -> dict[str, float | int]:
    result: dict[str, float | int] = {"geometries": int(len(rows))}
    for k in (1, 3, 5):
        result[f"top_{k}_hit_rate"] = float(rows[f"top_{k}_hit"].mean())
        result[f"near_optimal_top_{k}_rate"] = float(
            rows[f"near_optimal_top_{k}_hit"].mean()
        )
    result.update(
        {
            "mrr": float(rows["reciprocal_rank"].mean()),
            "mean_min_quality_regret": float(rows["min_quality_regret"].mean()),
            "median_min_quality_regret": float(
                rows["min_quality_regret"].median()
            ),
        }
    )
    return result


def evaluate_recommendations(prediction: pd.DataFrame) -> dict[str, object]:
    fixed_rows = recommendation_rows(prediction, "fixed_pred_")
    cv_fixed_rows = recommendation_rows(prediction, "cv_fixed_pred_")
    tuned_rows = recommendation_rows(prediction, "pred_")
    fixed_rows.to_csv(DERIVED / "fixed_oof_recommendations.csv", index=False)
    cv_fixed_rows.to_csv(
        DERIVED / "fixed_cv_rounds_oof_recommendations.csv", index=False
    )
    tuned_rows.to_csv(DERIVED / "optuna_oof_recommendations.csv", index=False)
    summary = {
        "fixed_lightgbm": recommendation_summary(fixed_rows),
        "fixed_cv_rounds_lightgbm": recommendation_summary(cv_fixed_rows),
        "optuna_lightgbm": recommendation_summary(tuned_rows),
    }
    (DERIVED / "optuna_recommendation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def full_data_studies(
    train: pd.DataFrame,
    features: list[str],
    trial_budget: int,
) -> tuple[dict[str, dict[str, object]], list[optuna.Study]]:
    configurations: dict[str, dict[str, object]] = {}
    studies: list[optuna.Study] = []
    for target_index, target in enumerate(TARGETS):
        study = optimise_study(
            f"deployment_{target}",
            train,
            features,
            target,
            trial_budget,
            seed_offset=900 + target_index,
        )
        studies.append(study)
        params, n_estimators = resolved_params(study)
        configurations[target] = {
            "cv_rmse_for_selection_only": float(study.best_value),
            "n_estimators": n_estimators,
            **params,
        }
    (OPTUNA_DIR / "deployment_best_params.json").write_text(
        json.dumps(configurations, indent=2), encoding="utf-8"
    )
    return configurations, studies


def fit_final_models(
    train: pd.DataFrame,
    features: list[str],
    configurations: dict[str, dict[str, object]],
) -> None:
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(train), size=min(1200, len(train)), replace=False)
    importance_rows: list[dict[str, object]] = []
    permutation_rows: list[dict[str, object]] = []

    for target in TARGETS:
        config = dict(configurations[target])
        config.pop("cv_rmse_for_selection_only")
        n_estimators = int(config.pop("n_estimators"))
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", estimator(config, n_estimators)),
            ]
        )
        pipeline.fit(train[features], train[target])
        joblib.dump(pipeline, OPTUNA_DIR / f"final_model_{target}.joblib")
        booster = pipeline.named_steps["model"].booster_
        gains = booster.feature_importance(importance_type="gain")
        splits = booster.feature_importance(importance_type="split")
        for feature, gain, split in zip(features, gains, splits):
            importance_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "gain": float(gain),
                    "split": int(split),
                }
            )

        permutation = permutation_importance(
            pipeline,
            train.iloc[sample_idx][features],
            train.iloc[sample_idx][target],
            scoring="r2",
            n_repeats=5,
            random_state=SEED,
            n_jobs=-1,
        )
        for feature, mean_value, sd_value in zip(
            features, permutation.importances_mean, permutation.importances_std
        ):
            permutation_rows.append(
                {
                    "target": target,
                    "feature": feature,
                    "importance_mean": float(mean_value),
                    "importance_std": float(sd_value),
                }
            )

    pd.DataFrame(importance_rows).to_csv(
        DERIVED / "optuna_feature_importance.csv", index=False
    )
    pd.DataFrame(permutation_rows).to_csv(
        DERIVED / "optuna_permutation_importance.csv", index=False
    )


def export_trial_tables(studies: list[optuna.Study]) -> None:
    frames: list[pd.DataFrame] = []
    for study in studies:
        frame = study.trials_dataframe()
        frame.insert(0, "study_name", study.study_name)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_csv(
        OPTUNA_DIR / "all_trials.csv", index=False
    )


def plot_optimisation(
    nested_studies: list[optuna.Study],
    deployment_studies: list[optuna.Study],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
    target_colours = {"min_quality": NAVY, "avg_quality": ORANGE}
    for study in deployment_studies:
        target = "min_quality" if "min_quality" in study.study_name else "avg_quality"
        values = np.asarray(
            [
                t.value
                for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and t.value is not None
            ],
            dtype=float,
        )
        best = np.minimum.accumulate(values)
        axes[0].plot(
            np.arange(1, len(best) + 1),
            best,
            marker="o",
            ms=2.8,
            lw=1.4,
            color=target_colours[target],
            label="Minimum quality" if target == "min_quality" else "Average quality",
        )
    axes[0].set_xlabel("Completed Optuna trial")
    axes[0].set_ylabel("Best mean inner-fold RMSE")
    axes[0].set_title("Optimisation history on the full dataset")
    axes[0].legend(frameon=False)

    rows = []
    for study in nested_studies:
        parts = study.study_name.split("_")
        target = "min_quality" if "min_quality" in study.study_name else "avg_quality"
        fold = int(parts[-1])
        rows.append(
            {
                "target": target,
                "fold": fold,
                "rmse": study.best_value,
                "trees": study.best_trial.user_attrs["mean_best_iteration"],
            }
        )
    frame = pd.DataFrame(rows)
    for index, target in enumerate(TARGETS):
        part = frame[frame.target == target].sort_values("fold")
        label = "Minimum quality" if target == "min_quality" else "Average quality"
        axes[1].plot(
            part.fold,
            part.trees,
            marker="o",
            lw=1.4,
            color=target_colours[target],
            label=label,
        )
    axes[1].set_xticks(range(1, OUTER_FOLDS + 1))
    axes[1].set_xlabel("Outer fold")
    axes[1].set_ylabel("Selected boosting iterations")
    axes[1].set_title("Configuration stability across outer folds")
    axes[1].legend(frameon=False)
    fig.suptitle("Group-aware Optuna optimisation diagnostics", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "optuna_optimisation")

    importance_records = []
    for study in deployment_studies:
        target = "min_quality" if "min_quality" in study.study_name else "avg_quality"
        try:
            importances = get_param_importances(study)
        except Exception as exc:  # pragma: no cover - diagnostic fallback
            warnings.warn(f"Could not compute Optuna parameter importance: {exc}")
            continue
        for parameter, value in importances.items():
            importance_records.append(
                {"target": target, "parameter": parameter, "importance": value}
            )
    importance_frame = pd.DataFrame(importance_records)
    importance_frame.to_csv(OPTUNA_DIR / "parameter_importance.csv", index=False)
    if importance_frame.empty:
        return
    selected = (
        importance_frame.groupby("parameter")["importance"]
        .mean()
        .nlargest(8)
        .index
    )
    display = importance_frame[importance_frame.parameter.isin(selected)].copy()
    labels = {
        "min_child_samples": "Minimum samples per leaf",
        "colsample_bytree": "Feature fraction",
        "learning_rate": "Learning rate",
        "min_split_gain": "Minimum split gain",
        "reg_lambda": "L2 regularisation",
        "reg_alpha": "L1 regularisation",
        "num_leaves": "Number of leaves",
        "subsample": "Row fraction",
        "max_depth": "Maximum depth",
        "max_bin": "Maximum bins",
    }
    display["parameter"] = display.parameter.map(labels).fillna(display.parameter)
    display["target"] = display.target.map(
        {"min_quality": "Minimum quality", "avg_quality": "Average quality"}
    )
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    sns.barplot(
        data=display,
        y="parameter",
        x="importance",
        hue="target",
        palette=[NAVY, ORANGE],
        ax=ax,
    )
    ax.set_xlabel("Optuna importance share")
    ax.set_ylabel("")
    ax.set_title("Hyperparameter importance within the searched space")
    ax.legend(title="", frameon=False)
    fig.tight_layout()
    save_figure(fig, "optuna_parameter_importance")


def main() -> None:
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.INFO)
    train, features = load_data()
    print(
        f"Loaded {len(train):,} successful runs, "
        f"{train.geometry_key.nunique()} geometries, {len(features)} inputs.",
        flush=True,
    )
    prediction, _, nested_studies = nested_evaluation(
        train, features, args.nested_trials
    )
    pooled, folds = regression_tables(prediction)
    recommendations = evaluate_recommendations(prediction)
    configurations, deployment_studies = full_data_studies(
        train, features, args.final_trials
    )
    fit_final_models(train, features, configurations)
    export_trial_tables([*nested_studies, *deployment_studies])
    plot_optimisation(nested_studies, deployment_studies)

    audit = {
        "study_protocol_version": STUDY_PROTOCOL_VERSION,
        "study_database": str(DB.relative_to(ROOT)),
        "nested_sampled_trials_per_outer_fold_and_target": args.nested_trials,
        "nested_total_trials_including_reference": args.nested_trials + 1,
        "deployment_sampled_trials_per_target": args.final_trials,
        "deployment_total_trials_including_reference": args.final_trials + 1,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "parallel_trials": PARALLEL_TRIALS,
        "nested_trial_state_counts": {
            study.study_name: {
                state.name: sum(trial.state == state for trial in study.trials)
                for state in optuna.trial.TrialState
                if any(trial.state == state for trial in study.trials)
            }
            for study in nested_studies
        },
        "outer_training_geometries_approximately": int(
            train.geometry_key.nunique() * (OUTER_FOLDS - 1) / OUTER_FOLDS
        ),
        "outer_test_geometries_approximately": int(
            train.geometry_key.nunique() / OUTER_FOLDS
        ),
        "selection_metric": "mean inner-fold RMSE",
        "primary_evidence": (
            "ten-fold outer grouped out-of-fold predictions; inner scores are "
            "selection diagnostics only"
        ),
        "evidence_scope": "primary internal comparison, not external confirmation",
        "analyst_adaptivity_note": (
            "Earlier analyses on the same dataset informed the focused search "
            "space and audit design; a new temporal batch is required for "
            "independent confirmation."
        ),
        "primary_comparator": "fixed_cv_rounds",
        "legacy_reference_preregistered": False,
        "legacy_reference_note": (
            "The 600-tree values are recorded source-code defaults, but the "
            "available artefacts do not prove independent preregistration."
        ),
        "early_stopping_note": (
            "Inner validation folds stop boosting and score the candidate. This "
            "is applied symmetrically to fixed_cv_rounds and Optuna; only outer "
            "OOF predictions estimate generalisation."
        ),
        "separate_holdout_role": (
            "already inspected and therefore consumed; sensitivity analysis only"
        ),
        "comparison_protocols": {
            "fixed": (
                "legacy recorded configuration with 600 boosting rounds; "
                "secondary sensitivity reference"
            ),
            "fixed_cv_rounds": (
                "same fixed hyperparameters with boosting rounds selected by the "
                "same inner-fold early-stopping protocol as Optuna"
            ),
            "optuna": "best inner-fold trial with its selected boosting rounds",
        },
        "rows": len(train),
        "geometries": int(train.geometry_key.nunique()),
        "features": len(features),
        "pooled_metrics": pooled.to_dict(orient="records"),
        "fold_metrics": folds.to_dict(orient="records"),
        "recommendations": recommendations,
        "deployment_configuration": configurations,
    }
    (DERIVED / "optuna_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("Nested optimisation and evaluation completed.", flush=True)


if __name__ == "__main__":
    main()
