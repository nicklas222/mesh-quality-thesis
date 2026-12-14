"""Generate the extended thesis analysis after Optuna optimisation.

Inputs are confined to the separate thesis folder.  The script creates the
dataset audit, readable correlation views, model diagnostics, learning curves,
SHAP/importance plots, and bidirectional staged pruning results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import pearsonr, spearmanr
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source_results"
RAW = ROOT / "data" / "meshing_attempts.csv"
DERIVED = ROOT / "analysis" / "derived"
OPTUNA_DIR = ROOT / "analysis" / "optuna"
OUT = ROOT / "figures" / "results"

TARGETS = ("min_quality", "avg_quality")
PARAMETERS = ("size_factor", "maximum_refinement")
SEED = 42
FOLDS = 5

NAVY = "#26384A"
BLUE = "#56728C"
SLATE = "#7A8793"
LIGHT = "#DCE3E8"
ORANGE = "#A9653A"
GREEN = "#4F766C"
RED = "#8B4D4D"

for directory in (DERIVED, OUT):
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


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight")
    plt.close(fig)


def clean_feature(name: str) -> str:
    text = name.removeprefix("feature_")
    replacements = {
        "small_feature_ratio_to_bbox": "Small-feature ratio / bbox",
        "small_edge_ratio_lt_0_005_bbox": "Small-edge ratio (<0.5% bbox)",
        "small_edge_ratio_lt_0_001_bbox": "Small-edge ratio (<0.1% bbox)",
        "small_face_ratio_lt_0_0001_bbox_area": "Small-face ratio",
        "curved_entity_count": "Curved-entity count",
        "curved_entity_ratio": "Curved-entity ratio",
        "bbox_aspect_ratio": "Bounding-box aspect ratio",
        "bbox_diag": "Bounding-box diagonal",
        "bbox_dx": "Bounding-box extent x",
        "bbox_dy": "Bounding-box extent y",
        "bbox_dz": "Bounding-box extent z",
        "bbox_min_x": "Bounding-box minimum x",
        "bbox_min_y": "Bounding-box minimum y",
        "bbox_min_z": "Bounding-box minimum z",
        "bbox_max_x": "Bounding-box maximum x",
        "bbox_max_y": "Bounding-box maximum y",
        "bbox_max_z": "Bounding-box maximum z",
        "file_size_bytes": "STEP file size",
        "face_count": "Face count",
        "edge_count": "Edge count",
        "vertex_count": "Vertex count",
        "face_aspect_proxy_mean": "Mean face-aspect proxy",
        "face_aspect_proxy_p90": "Face-aspect proxy p90",
        "face_aspect_proxy_p95": "Face-aspect proxy p95",
        "effective_edge_length_min": "Minimum effective edge length",
        "face_area_p10": "Face area p10",
        "face_area_min": "Minimum face area",
        "edge_length_median": "Median edge length",
        "edge_length_p90": "Edge length p90",
        "surface_area": "Surface area",
        "volume": "Volume",
        "maximum_refinement": "Maximum refinement",
        "size_factor": "Size factor",
    }
    return replacements.get(text, text.replace("_", " ").capitalize())


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, dict]]:
    train = pd.read_csv(
        SOURCE / "model_metrics" / "quality_training_dataset_used.csv",
        low_memory=False,
    )
    raw = pd.read_csv(RAW, low_memory=False)
    features = (
        pd.read_csv(SOURCE / "model_metrics" / "used_model_features.csv")["feature"]
        .astype(str)
        .tolist()
    )
    train.loc[:, features] = train.loc[:, features].replace(
        [np.inf, -np.inf], np.nan
    )
    configurations = json.loads(
        (OPTUNA_DIR / "deployment_best_params.json").read_text(encoding="utf-8")
    )
    return train, raw, features, configurations


def tuned_pipeline(config: dict[str, object]) -> Pipeline:
    config = dict(config)
    config.pop("cv_rmse_for_selection_only", None)
    n_estimators = int(config.pop("n_estimators"))
    subsample_freq = int(config.pop("subsample_freq", 1))
    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        subsample_freq=subsample_freq,
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
        **config,
    )
    return Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("model", model)]
    )


def plot_target_distributions(train: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
    titles = {
        "min_quality": "Minimum mesh quality",
        "avg_quality": "Average mesh quality",
    }
    for ax, target in zip(axes, TARGETS):
        sns.histplot(train[target], bins=36, color=BLUE, edgecolor="white", ax=ax)
        ax.axvline(
            train[target].median(),
            color=ORANGE,
            lw=1.4,
            ls="--",
            label="Median",
        )
        ax.set_title(titles[target])
        ax.set_xlabel("Observed quality")
        ax.set_ylabel("Mesh runs")
        ax.legend(frameon=False)
    fig.suptitle("Distribution of the two regression targets", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "target_distributions")


def plot_parameter_effects(train: pd.DataFrame) -> None:
    means = train.groupby(list(PARAMETERS))[list(TARGETS)].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    titles = {
        "min_quality": "Mean minimum quality",
        "avg_quality": "Mean average quality",
    }
    for ax, target in zip(axes, TARGETS):
        pivot = means.pivot(
            index="maximum_refinement", columns="size_factor", values=target
        ).sort_index(ascending=False)
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap=sns.light_palette(BLUE, as_cmap=True),
            cbar_kws={"label": "Observed mean"},
            ax=ax,
        )
        ax.set_xlabel("Size factor")
        ax.set_ylabel("Maximum refinement")
        ax.set_title(titles[target])
    fig.suptitle("Observed quality across the parameter grid", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "observed_parameter_effects")


def dataset_analysis(train: pd.DataFrame, raw: pd.DataFrame, features: list[str]) -> None:
    status_counts = raw["status"].value_counts()
    geometry_status_rows = []
    for geometry, part in raw.groupby("file"):
        successful = int((part.status == "ok").sum())
        failed = int((part.status == "failed").sum())
        if successful == 9:
            cohort = "Complete quality grid"
        elif successful > 0:
            cohort = "Partial quality grid"
        elif failed > 0:
            cohort = "All logged runs failed"
        else:
            cohort = "Skipped"
        geometry_status_rows.append(
            {
                "geometry": geometry,
                "cohort": cohort,
                "successful_runs": successful,
                "logged_runs": len(part),
            }
        )
    cohorts = pd.DataFrame(geometry_status_rows)
    cohort_counts = cohorts.cohort.value_counts()

    one_per_geometry = train.sort_values("geometry_key").drop_duplicates(
        "geometry_key"
    )
    missing = (
        one_per_geometry[features]
        .isna()
        .mean()
        .sort_values(ascending=False)
        .rename("missing_fraction")
        .reset_index(name="missing_fraction")
    )
    missing.columns = ["feature", "missing_fraction"]
    missing.to_csv(DERIVED / "descriptor_missingness.csv", index=False)

    grid = (
        raw.dropna(subset=list(PARAMETERS))
        .groupby(list(PARAMETERS))
        .agg(
            attempts=("status", "size"),
            successful=("status", lambda x: int((x == "ok").sum())),
        )
        .reset_index()
    )
    grid["success_rate"] = grid.successful / grid.attempts
    grid.to_csv(DERIVED / "success_by_parameter_cell.csv", index=False)

    summary = {
        "logged_attempts": int(len(raw)),
        "geometries": int(raw.file.nunique()),
        "successful_runs": int(status_counts.get("ok", 0)),
        "failed_runs": int(status_counts.get("failed", 0)),
        "skipped_rows": int(status_counts.get("skipped_geometry", 0)),
        "complete_geometries": int(
            cohort_counts.get("Complete quality grid", 0)
        ),
        "partial_geometries": int(cohort_counts.get("Partial quality grid", 0)),
        "all_failed_geometries": int(
            cohort_counts.get("All logged runs failed", 0)
        ),
        "skipped_geometries": int(cohort_counts.get("Skipped", 0)),
        "features_with_any_missingness": int((missing.missing_fraction > 0).sum()),
        "maximum_descriptor_missing_fraction": float(missing.missing_fraction.max()),
        "target_spearman": float(
            spearmanr(train.min_quality, train.avg_quality).statistic
        ),
    }
    (DERIVED / "extended_dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4))
    order = [
        "Complete quality grid",
        "Partial quality grid",
        "All logged runs failed",
        "Skipped",
    ]
    values = [int(cohort_counts.get(name, 0)) for name in order]
    colours = [NAVY, GREEN, ORANGE, SLATE]
    bars = axes[0, 0].barh(order[::-1], values[::-1], color=colours[::-1])
    axes[0, 0].set_xlabel("Geometries")
    axes[0, 0].set_title("Geometry-level dataset composition")
    for bar, value in zip(bars, values[::-1]):
        axes[0, 0].text(
            value + 5,
            bar.get_y() + bar.get_height() / 2,
            str(value),
            va="center",
        )
    axes[0, 0].set_xlim(0, max(values) * 1.16)

    run_order = ["ok", "failed", "skipped_geometry"]
    run_labels = ["Successful", "Failed", "Skipped"]
    run_values = [int(status_counts.get(name, 0)) for name in run_order]
    bars = axes[0, 1].bar(run_labels, run_values, color=[NAVY, ORANGE, SLATE])
    axes[0, 1].set_ylabel("Logged attempts")
    axes[0, 1].set_title("Run-level outcomes")
    for bar, value in zip(bars, run_values):
        axes[0, 1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 80,
            f"{value:,}",
            ha="center",
        )

    axes[1, 0].hexbin(
        train.min_quality,
        train.avg_quality,
        gridsize=38,
        mincnt=1,
        cmap="Blues",
    )
    axes[1, 0].set_xlabel("Minimum quality")
    axes[1, 0].set_ylabel("Average quality")
    axes[1, 0].set_title(
        f"Target relationship (Spearman rho = {summary['target_spearman']:.2f})"
    )

    success_pivot = grid.pivot(
        index="maximum_refinement", columns="size_factor", values="success_rate"
    ).sort_index(ascending=False)
    sns.heatmap(
        success_pivot,
        annot=True,
        fmt=".1%",
        cmap=sns.light_palette(BLUE, as_cmap=True),
        vmin=0.80,
        vmax=0.90,
        cbar_kws={"label": "Run success rate"},
        ax=axes[1, 1],
    )
    axes[1, 1].set_xlabel("Size factor")
    axes[1, 1].set_ylabel("Maximum refinement")
    axes[1, 1].set_title("Success rate by parameter cell")
    fig.suptitle("Dataset composition and outcome availability", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "dataset_overview")

    descriptor_specs = [
        ("feature_face_count", "Face count", True),
        ("feature_edge_count", "Edge count", True),
        ("feature_bbox_aspect_ratio", "Bounding-box aspect ratio", True),
        (
            "feature_small_feature_ratio_to_bbox",
            "Small-feature ratio / bbox",
            True,
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.5))
    for ax, (feature, label, log_scale) in zip(axes.flat, descriptor_specs):
        values = one_per_geometry[feature].replace([np.inf, -np.inf], np.nan).dropna()
        positive = values[values > 0]
        if log_scale and len(positive):
            sns.histplot(np.log10(positive), bins=28, color=BLUE, ax=ax)
            ax.set_xlabel(f"log$_{{10}}$({label})")
        else:
            sns.histplot(values, bins=28, color=BLUE, ax=ax)
            ax.set_xlabel(label)
        ax.set_ylabel("Geometries")
        ax.set_title(label)
    fig.suptitle(
        "Representative geometric-descriptor distributions",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "descriptor_distributions")


def importance_order(features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    importance = pd.read_csv(DERIVED / "optuna_feature_importance.csv")
    importance["normalised_gain"] = importance.groupby("target")["gain"].transform(
        lambda x: x / x.sum() if x.sum() else 0.0
    )
    combined = (
        importance.groupby("feature", as_index=False)
        .agg(mean_normalised_gain=("normalised_gain", "mean"))
        .sort_values("mean_normalised_gain", ascending=False)
    )
    combined.to_csv(DERIVED / "combined_optuna_gain_order.csv", index=False)
    geometry_order = [
        feature
        for feature in combined.feature
        if feature in features and feature not in PARAMETERS
    ]
    return importance, geometry_order


def correlation_analysis(train: pd.DataFrame, geometry_order: list[str]) -> None:
    geometry = train.sort_values("geometry_key").drop_duplicates("geometry_key")
    valid = [
        feature
        for feature in geometry_order
        if geometry[feature].notna().sum() >= 50
        and geometry[feature].nunique(dropna=True) > 1
    ]
    full_corr = geometry[valid].corr(method="spearman").fillna(0.0)
    corr_values = full_corr.to_numpy(copy=True)
    np.fill_diagonal(corr_values, 1.0)
    full_corr = pd.DataFrame(corr_values, index=valid, columns=valid)
    distance = 1.0 - np.abs(corr_values)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    order = leaves_list(tree)

    pair_rows = []
    for left_index, left in enumerate(valid):
        for right in valid[left_index + 1 :]:
            rho = float(full_corr.loc[left, right])
            pair_rows.append(
                {
                    "feature_a": left,
                    "feature_b": right,
                    "spearman_rho": rho,
                    "absolute_rho": abs(rho),
                }
            )
    pairs = pd.DataFrame(pair_rows).sort_values("absolute_rho", ascending=False)
    pairs.to_csv(DERIVED / "feature_correlations.csv", index=False)
    pairs.head(20).to_csv(DERIVED / "top_correlated_pairs.csv", index=False)

    selected = [feature for feature in geometry_order if feature in valid][:24]
    selected_corr = geometry[selected].corr(method="spearman").fillna(0.0)
    selected_values = selected_corr.to_numpy(copy=True)
    np.fill_diagonal(selected_values, 1.0)
    selected_distance = 1.0 - np.abs(selected_values)
    np.fill_diagonal(selected_distance, 0.0)
    selected_tree = linkage(
        squareform(selected_distance, checks=False), method="average"
    )
    selected_order = leaves_list(selected_tree)
    selected_corr = selected_corr.iloc[selected_order, selected_order]
    selected_corr.index = [clean_feature(x) for x in selected_corr.index]
    selected_corr.columns = [clean_feature(x) for x in selected_corr.columns]

    fig, ax = plt.subplots(figsize=(10.4, 9.1))
    sns.heatmap(
        selected_corr,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"label": "Spearman correlation", "shrink": 0.76},
        ax=ax,
    )
    ax.tick_params(axis="x", labelsize=7.2, rotation=55)
    ax.tick_params(axis="y", labelsize=7.2, rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        "Correlation map of the 24 most model-relevant geometric descriptors",
        pad=12,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "feature_correlation_map")

    ordered = full_corr.iloc[order, order]
    fig, ax = plt.subplots(figsize=(8.2, 7.5))
    sns.heatmap(
        ordered,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "Spearman correlation", "shrink": 0.76},
        ax=ax,
    )
    ax.set_xlabel("Clustered descriptor order")
    ax.set_ylabel("Clustered descriptor order")
    ax.set_title(
        f"Full correlation structure ({len(valid)} usable descriptors)",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "feature_correlation_overview_full")

    summary = {
        "features_usable": len(valid),
        "pairs_abs_rho_ge_0_80": int((pairs.absolute_rho >= 0.80).sum()),
        "pairs_abs_rho_ge_0_90": int((pairs.absolute_rho >= 0.90).sum()),
        "pairs_abs_rho_ge_0_95": int((pairs.absolute_rho >= 0.95).sum()),
        "labelled_main_map_features": len(selected),
    }
    (DERIVED / "correlation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def model_diagnostics(train: pd.DataFrame) -> None:
    prediction = pd.read_csv(DERIVED / "optuna_nested_oof_predictions.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    labels = {
        "min_quality": "Minimum quality",
        "avg_quality": "Average quality",
    }
    colours = {"min_quality": NAVY, "avg_quality": ORANGE}
    for column, target in enumerate(TARGETS):
        observed = prediction[target].to_numpy()
        predicted = prediction[f"pred_{target}"].to_numpy()
        residual = observed - predicted
        low = min(observed.min(), predicted.min())
        high = max(observed.max(), predicted.max())
        axes[0, column].hexbin(
            observed,
            predicted,
            gridsize=36,
            mincnt=1,
            cmap="Blues" if target == "min_quality" else "Oranges",
        )
        axes[0, column].plot([low, high], [low, high], "--", color="black", lw=1)
        axes[0, column].set_xlabel("Observed quality")
        axes[0, column].set_ylabel("Out-of-fold prediction")
        axes[0, column].set_title(labels[target])

        axes[1, column].scatter(
            predicted,
            residual,
            s=8,
            alpha=0.24,
            color=colours[target],
            edgecolors="none",
        )
        axes[1, column].axhline(0, color="black", lw=1, ls="--")
        axes[1, column].set_xlabel("Out-of-fold prediction")
        axes[1, column].set_ylabel("Residual (observed - predicted)")
    fig.suptitle(
        "Nested out-of-fold diagnostics for the Optuna-selected pipeline",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "regression_diagnostics")


def plot_importance_and_shap(train: pd.DataFrame, features: list[str]) -> None:
    importance = pd.read_csv(DERIVED / "optuna_feature_importance.csv")
    importance["gain_share"] = importance.groupby("target")["gain"].transform(
        lambda x: x / x.sum() if x.sum() else 0.0
    )
    permutation = pd.read_csv(DERIVED / "optuna_permutation_importance.csv")
    target_labels = {
        "min_quality": "Minimum quality",
        "avg_quality": "Average quality",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, target, colour in zip(axes, TARGETS, (NAVY, ORANGE)):
        top = (
            importance[importance.target == target]
            .nlargest(12, "gain_share")
            .sort_values("gain_share")
        )
        ax.barh(
            [clean_feature(x) for x in top.feature],
            top.gain_share,
            color=colour,
        )
        ax.set_xlabel("Share of total split gain")
        ax.set_title(target_labels[target])
    fig.suptitle("Gain importance of the final Optuna models", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "gain_importance")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, target, colour in zip(axes, TARGETS, (NAVY, ORANGE)):
        top = (
            permutation[permutation.target == target]
            .nlargest(12, "importance_mean")
            .sort_values("importance_mean")
        )
        ax.barh(
            [clean_feature(x) for x in top.feature],
            top.importance_mean,
            xerr=top.importance_std,
            color=colour,
            error_kw={"elinewidth": 0.8, "capsize": 2},
        )
        ax.axvline(0, color="black", lw=0.7)
        ax.set_xlabel("Decrease in $R^2$ after permutation")
        ax.set_title(target_labels[target])
    fig.suptitle(
        "Permutation importance of the final Optuna models (training sample)",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "permutation_importance")

    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(train), size=min(1200, len(train)), replace=False)
    for target in TARGETS:
        pipeline = joblib.load(OPTUNA_DIR / f"final_model_{target}.joblib")
        x_sample = pipeline.named_steps["imputer"].transform(
            train.iloc[sample_idx][features]
        )
        explainer = shap.TreeExplainer(pipeline.named_steps["model"])
        shap_values = explainer.shap_values(x_sample)
        explained = np.asarray(shap_values).sum(axis=1) + float(np.asarray(explainer.expected_value).ravel()[0])
        predicted = pipeline.named_steps["model"].booster_.predict(x_sample, num_threads=1)
        maximum_error = float(np.max(np.abs(explained - predicted)))
        if maximum_error > 1e-6:
            raise RuntimeError(f"SHAP additivity failed for {target}: {maximum_error}")
        np.savez_compressed(DERIVED / f"shap_values_{target}.npz", values=shap_values,
                            sample_indices=sample_idx, features=np.asarray(features),
                            expected_value=np.asarray(explainer.expected_value),
                            imputed_inputs=x_sample, predictions=predicted)
        pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(shap_values).mean(axis=0)}).sort_values(
            "mean_abs_shap", ascending=False).to_csv(DERIVED / f"shap_importance_{target}.csv", index=False)
        (DERIVED / f"shap_additivity_{target}.json").write_text(json.dumps(
            {"sample_size": len(sample_idx), "max_error": maximum_error,
             "scope": "descriptive final full-data model, not held-out performance"}, indent=2), encoding="utf-8")
        display = pd.DataFrame(
            x_sample,
            columns=[clean_feature(feature) for feature in features],
        )
        plt.figure(figsize=(8.0, 5.8))
        shap.summary_plot(
            shap_values,
            display,
            max_display=14,
            show=False,
            plot_size=None,
        )
        plt.title(
            f"SHAP summary: {target_labels[target]}",
            fontweight="bold",
            pad=10,
        )
        plt.tight_layout()
        plt.savefig(
            OUT / f"shap_summary_beeswarm_{target}.png",
            bbox_inches="tight",
            dpi=300,
        )
        plt.savefig(
            OUT / f"shap_summary_beeswarm_{target}.pdf",
            bbox_inches="tight",
        )
        plt.close()


def baseline_comparison() -> None:
    tuned_metrics = pd.read_csv(DERIVED / "optuna_regression_metrics_pooled.csv")
    baselines = pd.read_csv(DERIVED / "baseline_regression_metrics.csv")
    recommendation = json.loads(
        (DERIVED / "optuna_recommendation_summary.json").read_text(encoding="utf-8")
    )
    fixed_parameter = json.loads(
        (DERIVED / "recommendation_comparison.json").read_text(encoding="utf-8")
    )["fixed_parameter"]

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    target_x = np.arange(2)
    width = 0.19
    model_specs = [
        ("global_mean", "Global mean", SLATE),
        ("parameter_only", "Parameter only", GREEN),
        ("fixed", "Fixed LightGBM", BLUE),
        ("optuna", "Optuna pipeline", NAVY),
    ]
    for model_index, (model, label, colour) in enumerate(model_specs):
        if model in ("global_mean", "parameter_only"):
            source = baselines[baselines.model == model]
        else:
            source = tuned_metrics[tuned_metrics.model == model]
        values = [
            float(source.loc[source.target == target, "r2"].iloc[0])
            for target in TARGETS
        ]
        axes[0].bar(
            target_x + (model_index - 1.5) * width,
            values,
            width,
            color=colour,
            label=label,
        )
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].set_xticks(target_x, ["Minimum", "Average"])
    axes[0].set_ylabel("Out-of-fold $R^2$")
    axes[0].set_title("Regression")
    axes[0].legend(frameon=False, fontsize=7)

    recommendation_specs = [
        ("Fixed parameter", fixed_parameter, ORANGE),
        ("Fixed LightGBM", recommendation["fixed_lightgbm"], BLUE),
        ("Optuna pipeline", recommendation["optuna_lightgbm"], NAVY),
    ]
    metrics = ["top_1_hit_rate", "near_optimal_top_1_rate", "mrr"]
    metric_labels = ["Top-1", "Near-optimal", "MRR"]
    x = np.arange(3)
    for index, (label, source, colour) in enumerate(recommendation_specs):
        axes[1].bar(
            x + (index - 1) * 0.24,
            [source[name] for name in metrics],
            0.24,
            label=label,
            color=colour,
        )
    axes[1].set_xticks(x, metric_labels)
    axes[1].set_ylim(0, 0.68)
    axes[1].set_ylabel("Rate / score")
    axes[1].set_title("Recommendation")
    axes[1].legend(frameon=False, fontsize=7)

    regrets = [source["mean_min_quality_regret"] for _, source, _ in recommendation_specs]
    axes[2].bar(
        range(3),
        regrets,
        color=[spec[2] for spec in recommendation_specs],
        width=0.62,
    )
    axes[2].set_xticks(
        range(3), ["Fixed\nparameter", "Fixed\nLightGBM", "Optuna\npipeline"]
    )
    axes[2].set_ylabel("Mean minimum-quality regret")
    axes[2].set_title("Top-1 regret")
    for index, value in enumerate(regrets):
        axes[2].text(index, value + 0.0006, f"{value:.3f}", ha="center")
    fig.suptitle(
        "Performance comparison including the Optuna-selected pipeline",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "baseline_comparison")


def learning_curves(
    train: pd.DataFrame,
    features: list[str],
    configurations: dict[str, dict[str, object]],
) -> None:
    geometry_counts = [40, 80, 120, 200, 300, 400]
    splitter = GroupKFold(n_splits=FOLDS)
    rows: list[dict[str, object]] = []
    for fold, (train_idx, valid_idx) in enumerate(
        splitter.split(train, groups=train.geometry_key), start=1
    ):
        outer_train = train.iloc[train_idx]
        outer_valid = train.iloc[valid_idx]
        unique_groups = outer_train.geometry_key.drop_duplicates().to_numpy()
        rng = np.random.default_rng(SEED + fold)
        ordered_groups = rng.permutation(unique_groups)
        for count in geometry_counts:
            selected_groups = set(ordered_groups[:count])
            subset = outer_train[outer_train.geometry_key.isin(selected_groups)]
            for target in TARGETS:
                pipeline = tuned_pipeline(configurations[target])
                pipeline.fit(subset[features], subset[target])
                train_prediction = pipeline.predict(subset[features])
                valid_prediction = pipeline.predict(outer_valid[features])
                rows.extend(
                    [
                        {
                            "fold": fold,
                            "target": target,
                            "geometries": count,
                            "partition": "Training",
                            "r2": r2_score(subset[target], train_prediction),
                        },
                        {
                            "fold": fold,
                            "target": target,
                            "geometries": count,
                            "partition": "Validation",
                            "r2": r2_score(outer_valid[target], valid_prediction),
                        },
                    ]
                )
        print(f"learning curve: completed outer fold {fold}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(DERIVED / "learning_curve_metrics.csv", index=False)

    summary = (
        frame.groupby(["target", "geometries", "partition"])["r2"]
        .agg(["mean", "std"])
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharey=True)
    labels = {"min_quality": "Minimum quality", "avg_quality": "Average quality"}
    for ax, target in zip(axes, TARGETS):
        for partition, colour, style in (
            ("Training", SLATE, "--"),
            ("Validation", NAVY, "-"),
        ):
            part = summary[
                (summary.target == target) & (summary.partition == partition)
            ].sort_values("geometries")
            x = part.geometries.to_numpy(dtype=float)
            mean = part["mean"].to_numpy(dtype=float)
            sd = part["std"].to_numpy(dtype=float)
            ax.plot(x, mean, marker="o", color=colour, ls=style, label=partition)
            ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.13)
        ax.axvline(120, color=ORANGE, lw=1.0, ls=":")
        ax.text(125, ax.get_ylim()[0] + 0.05, "previous endpoint", color=ORANGE)
        ax.set_xlabel("Training geometries per outer fold")
        ax.set_title(labels[target])
        ax.legend(frameon=False)
    axes[0].set_ylabel("$R^2$")
    fig.suptitle(
        "Grouped learning curves extended to the maximum held-out design",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "learning_curves")


def recommendation_rates(prediction: pd.DataFrame) -> dict[str, float]:
    group_sizes = prediction.groupby("geometry_key").size()
    complete = set(group_sizes[group_sizes == 9].index)
    exact: list[float] = []
    near: list[float] = []
    regret: list[float] = []
    for geometry_key, candidates in prediction.groupby("geometry_key"):
        if geometry_key not in complete:
            continue
        observed = candidates.sort_values(
            ["min_quality", "avg_quality"], ascending=False, kind="stable"
        )
        ranked = candidates.sort_values(
            ["pred_min_quality", "pred_avg_quality"],
            ascending=False,
            kind="stable",
        )
        best = observed.iloc[0]
        selected = ranked.iloc[0]
        exact.append(float(best.name == selected.name))
        near.append(float(best.min_quality - selected.min_quality <= 0.02 + 1e-12))
        regret.append(float(best.min_quality - selected.min_quality))
    return {
        "top_1": float(np.mean(exact)),
        "near_top_1": float(np.mean(near)),
        "mean_regret": float(np.mean(regret)),
    }


def bidirectional_pruning(
    train: pd.DataFrame,
    geometry_order: list[str],
    configurations: dict[str, dict[str, object]],
) -> None:
    remaining_counts = [123, 100, 80, 60, 40, 24, 12, 6, 0]
    splitter = GroupKFold(n_splits=FOLDS)
    splits = list(splitter.split(train, groups=train.geometry_key))
    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []

    for direction in ("least-important-first", "most-important-first"):
        for remaining in remaining_counts:
            if direction == "least-important-first":
                kept_geometry = geometry_order[:remaining]
            else:
                kept_geometry = geometry_order[-remaining:] if remaining else []
            selected_features = [*PARAMETERS, *kept_geometry]
            stage_prediction = train[
                ["geometry_key", *PARAMETERS, *TARGETS]
            ].copy()
            stage_prediction["pred_min_quality"] = np.nan
            stage_prediction["pred_avg_quality"] = np.nan
            stage_prediction["fold"] = 0
            for fold, (train_idx, valid_idx) in enumerate(splits, start=1):
                train_part = train.iloc[train_idx]
                valid_part = train.iloc[valid_idx]
                stage_prediction.loc[
                    stage_prediction.index[valid_idx], "fold"
                ] = fold
                for target in TARGETS:
                    pipeline = tuned_pipeline(configurations[target])
                    pipeline.fit(train_part[selected_features], train_part[target])
                    stage_prediction.loc[
                        stage_prediction.index[valid_idx], f"pred_{target}"
                    ] = pipeline.predict(valid_part[selected_features])
            ranking = recommendation_rates(stage_prediction)
            target_r2 = {}
            for target in TARGETS:
                target_r2[target] = float(
                    r2_score(
                        stage_prediction[target], stage_prediction[f"pred_{target}"]
                    )
                )
            metric_rows.append(
                {
                    "direction": direction,
                    "remaining_geometry_features": remaining,
                    "removed_geometry_features": 123 - remaining,
                    "r2_min_quality": target_r2["min_quality"],
                    "r2_avg_quality": target_r2["avg_quality"],
                    "mean_r2": float(np.mean(list(target_r2.values()))),
                    **ranking,
                }
            )
            stage_prediction.insert(0, "direction", direction)
            stage_prediction.insert(1, "remaining_geometry_features", remaining)
            prediction_rows.append(stage_prediction)
            print(
                f"pruning: {direction}, {remaining} geometric features remaining",
                flush=True,
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(DERIVED / "bidirectional_pruning_metrics.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        DERIVED / "bidirectional_pruning_predictions.csv", index=False
    )

    labels = {
        "least-important-first": "Remove least important first",
        "most-important-first": "Remove most important first",
    }
    colours = {
        "least-important-first": NAVY,
        "most-important-first": ORANGE,
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9))
    for direction in labels:
        part = metrics[metrics.direction == direction].sort_values(
            "remaining_geometry_features"
        )
        axes[0].plot(
            part.remaining_geometry_features,
            part.r2_min_quality,
            marker="o",
            color=colours[direction],
            label=labels[direction],
        )
        axes[1].plot(
            part.remaining_geometry_features,
            part.r2_avg_quality,
            marker="o",
            color=colours[direction],
            label=labels[direction],
        )
        axes[2].plot(
            part.remaining_geometry_features,
            part.top_1,
            marker="o",
            color=colours[direction],
            label=f"{labels[direction]}: exact",
        )
        axes[2].plot(
            part.remaining_geometry_features,
            part.near_top_1,
            marker="s",
            ls="--",
            color=colours[direction],
            label=f"{labels[direction]}: near-optimal",
        )
    axes[0].set_title("Minimum quality")
    axes[1].set_title("Average quality")
    axes[2].set_title("Recommendation")
    for ax in axes[:2]:
        ax.set_ylabel("Out-of-fold $R^2$")
        ax.axhline(0, color="black", lw=0.7)
    axes[2].set_ylabel("Top-1 rate")
    for ax in axes:
        ax.set_xlabel("Remaining geometric descriptors")
        ax.invert_xaxis()
    axes[0].legend(frameon=False, fontsize=7)
    axes[2].legend(frameon=False, fontsize=6.7)
    fig.suptitle(
        "Bidirectional staged pruning under grouped cross-validation",
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, "round_based_pruning")


def bootstrap_differences() -> None:
    prediction = pd.read_csv(DERIVED / "optuna_nested_oof_predictions.csv")
    recommendations_fixed = pd.read_csv(DERIVED / "fixed_oof_recommendations.csv")
    recommendations_tuned = pd.read_csv(DERIVED / "optuna_oof_recommendations.csv")
    rng = np.random.default_rng(SEED)
    groups = prediction.geometry_key.unique()
    regression_records = []
    recommendation_records = []
    grouped_prediction = [
        prediction[prediction.geometry_key == group] for group in groups
    ]
    aggregates: dict[str, dict[str, np.ndarray]] = {}
    for target in TARGETS:
        aggregates[target] = {
            "n": np.asarray([len(part) for part in grouped_prediction], dtype=float),
            "sum_y": np.asarray(
                [part[target].sum() for part in grouped_prediction], dtype=float
            ),
            "sum_y2": np.asarray(
                [(part[target] ** 2).sum() for part in grouped_prediction],
                dtype=float,
            ),
            "sse_tuned": np.asarray(
                [
                    ((part[target] - part[f"pred_{target}"]) ** 2).sum()
                    for part in grouped_prediction
                ],
                dtype=float,
            ),
            "sse_fixed": np.asarray(
                [
                    ((part[target] - part[f"fixed_pred_{target}"]) ** 2).sum()
                    for part in grouped_prediction
                ],
                dtype=float,
            ),
        }
    tuned_lookup = recommendations_tuned.set_index("geometry_key")
    fixed_lookup = recommendations_fixed.set_index("geometry_key")
    recommendation_groups = tuned_lookup.index.intersection(fixed_lookup.index).to_numpy()
    for iteration in range(1000):
        sampled_indices = rng.integers(0, len(groups), size=len(groups))
        weights = np.bincount(sampled_indices, minlength=len(groups)).astype(float)
        for target in TARGETS:
            aggregate = aggregates[target]
            n = float(weights @ aggregate["n"])
            sum_y = float(weights @ aggregate["sum_y"])
            sum_y2 = float(weights @ aggregate["sum_y2"])
            sst = sum_y2 - sum_y**2 / n
            tuned_r2 = 1.0 - float(weights @ aggregate["sse_tuned"]) / sst
            fixed_r2 = 1.0 - float(weights @ aggregate["sse_fixed"]) / sst
            regression_records.append(
                {
                    "iteration": iteration,
                    "target": target,
                    "r2_difference_optuna_minus_fixed": tuned_r2 - fixed_r2,
                }
            )
        sampled_recommendations = rng.choice(
            recommendation_groups,
            size=len(recommendation_groups),
            replace=True,
        )
        tuned = tuned_lookup.loc[sampled_recommendations]
        fixed = fixed_lookup.loc[sampled_recommendations]
        recommendation_records.append(
            {
                "iteration": iteration,
                "top1_difference_optuna_minus_fixed": float(
                    tuned.top_1_hit.mean() - fixed.top_1_hit.mean()
                ),
                "near_top1_difference_optuna_minus_fixed": float(
                    tuned.near_optimal_top_1_hit.mean()
                    - fixed.near_optimal_top_1_hit.mean()
                ),
                "regret_difference_optuna_minus_fixed": float(
                    tuned.min_quality_regret.mean()
                    - fixed.min_quality_regret.mean()
                ),
            }
        )
    regression = pd.DataFrame(regression_records)
    recommendation = pd.DataFrame(recommendation_records)
    summary_rows = []
    for target, part in regression.groupby("target"):
        values = part.r2_difference_optuna_minus_fixed
        summary_rows.append(
            {
                "comparison": f"r2_{target}_optuna_minus_fixed",
                "estimate": float(values.mean()),
                "ci_low": float(values.quantile(0.025)),
                "ci_high": float(values.quantile(0.975)),
            }
        )
    for column in recommendation.columns.drop("iteration"):
        values = recommendation[column]
        summary_rows.append(
            {
                "comparison": column,
                "estimate": float(values.mean()),
                "ci_low": float(values.quantile(0.025)),
                "ci_high": float(values.quantile(0.975)),
            }
        )
    pd.DataFrame(summary_rows).to_csv(
        DERIVED / "bootstrap_optuna_vs_fixed.csv", index=False
    )


def main() -> None:
    train, raw, features, configurations = load_data()
    plot_target_distributions(train)
    plot_parameter_effects(train)
    dataset_analysis(train, raw, features)
    _, geometry_order = importance_order(features)
    correlation_analysis(train, geometry_order)
    model_diagnostics(train)
    plot_importance_and_shap(train, features)
    baseline_comparison()
    learning_curves(train, features, configurations)
    bidirectional_pruning(train, geometry_order, configurations)
    bootstrap_differences()
    print("Extended thesis analysis completed.", flush=True)


if __name__ == "__main__":
    main()
