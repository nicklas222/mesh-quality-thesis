"""Create the two final thesis figures requested after the Optuna audit.

Outputs
-------
1. A readable lower-triangular correlation heatmap containing 18 important,
   non-redundant geometry descriptors and the two mesher controls.
2. Ten-fold grouped learning curves for minimum and average quality.  All 501
   labelled geometries contribute out-of-fold validation predictions; 450 is
   the largest common training size that preserves an unseen geometry cohort.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
    category=UserWarning,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "source_results"
DERIVED = ROOT / "analysis" / "derived"
OPTUNA_DIR = ROOT / "analysis" / "optuna"
OUT = ROOT / "figures" / "results"

TARGETS = ("min_quality", "avg_quality")
PARAMETERS = ("size_factor", "maximum_refinement")
SEED = 42
OUTER_FOLDS = 10
TRAIN_GEOMETRY_COUNTS = (50, 100, 150, 200, 300, 400, 450)
BOOTSTRAP_ITERATIONS = 5_000

NAVY = "#23445D"
BLUE = "#2878A5"
TEAL = "#2A8C82"
ORANGE = "#C56A2D"
SLATE = "#77838F"
GRID = "#D9E0E5"


def configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 320,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_inputs() -> tuple[pd.DataFrame, list[str]]:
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


def load_nested_outer_configurations() -> dict[tuple[int, str], dict[str, object]]:
    trials = pd.read_csv(OPTUNA_DIR / "all_trials.csv", low_memory=False)
    parameter_columns = [
        column for column in trials.columns if column.startswith("params_")
    ]
    integer_parameters = {
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "subsample_freq",
        "max_bin",
    }
    configurations: dict[tuple[int, str], dict[str, object]] = {}
    for fold in range(1, OUTER_FOLDS + 1):
        for target in TARGETS:
            study_name = f"nested_{target}_outer_{fold}"
            eligible = trials[
                trials["study_name"].eq(study_name)
                & trials["state"].eq("COMPLETE")
                & trials["value"].notna()
            ]
            if eligible.empty:
                raise RuntimeError(f"No completed trial found for {study_name}.")
            best = eligible.loc[eligible["value"].idxmin()]
            config: dict[str, object] = {}
            for column in parameter_columns:
                value = best[column]
                if pd.isna(value):
                    continue
                parameter = column.removeprefix("params_")
                config[parameter] = int(value) if parameter in integer_parameters else float(value)
            config["n_estimators"] = int(best["user_attrs_mean_best_iteration"])
            configurations[(fold, target)] = config
    if len(configurations) != OUTER_FOLDS * len(TARGETS):
        raise RuntimeError("Nested outer-fold configuration table is incomplete.")
    return configurations


FEATURE_LABELS = {
    "feature_small_edge_ratio_lt_0_005_bbox": "Small-edge ratio\n(<0.5% bbox)",
    "feature_small_edge_ratio_lt_0_001_bbox": "Small-edge ratio\n(<0.1% bbox)",
    "feature_small_feature_ratio_to_bbox": "Small-feature ratio\n/ bbox",
    "feature_small_face_ratio_lt_0_0001_bbox_area": "Small-face ratio",
    "feature_curved_entity_count": "Curved-entity count",
    "feature_bbox_aspect_ratio": "BBox aspect ratio",
    "feature_bbox_diag": "BBox diagonal",
    "feature_bbox_dx": "BBox extent x",
    "feature_bbox_dy": "BBox extent y",
    "feature_bbox_dz": "BBox extent z",
    "feature_bbox_min_x": "BBox minimum x",
    "feature_bbox_min_y": "BBox minimum y",
    "feature_bbox_min_z": "BBox minimum z",
    "feature_bbox_max_x": "BBox maximum x",
    "feature_bbox_max_y": "BBox maximum y",
    "feature_bbox_max_z": "BBox maximum z",
    "feature_file_size_bytes": "STEP file size",
    "feature_face_count": "Face count",
    "feature_edge_count": "Edge count",
    "feature_vertex_count": "Vertex count",
    "feature_face_aspect_proxy_mean": "Mean face-aspect\nproxy",
    "feature_face_aspect_proxy_p90": "Face-aspect\nproxy p90",
    "feature_face_aspect_proxy_p95": "Face-aspect\nproxy p95",
    "feature_face_aspect_proxy_max": "Maximum face-aspect\nproxy",
    "feature_effective_edge_length_min": "Minimum effective\nedge length",
    "feature_edge_length_min": "Minimum edge length",
    "feature_edge_length_median": "Median edge length",
    "feature_edge_length_p90": "Edge length p90",
    "feature_face_area_min": "Minimum face area",
    "feature_face_area_p10": "Face area p10",
    "feature_face_area_median": "Median face area",
    "feature_face_area_p90": "Face area p90",
    "feature_surface_area": "Surface area",
    "feature_volume": "Volume",
    "size_factor": "Size factor",
    "maximum_refinement": "Maximum refinement",
}


def feature_label(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    return name.removeprefix("feature_").replace("_", " ").capitalize()


def select_heatmap_features(
    train: pd.DataFrame,
    features: list[str],
    count: int = 18,
    redundancy_threshold: float = 0.90,
) -> tuple[list[str], pd.DataFrame]:
    geometry = train.sort_values("geometry_key").drop_duplicates("geometry_key")
    importance = pd.read_csv(DERIVED / "combined_optuna_gain_order.csv")
    candidates = [
        name
        for name in importance["feature"].astype(str)
        if name in features
        and name not in PARAMETERS
        and geometry[name].notna().sum() >= 50
        and geometry[name].nunique(dropna=True) > 1
    ]
    candidate_corr = geometry[candidates].corr(method="spearman").fillna(0.0)

    selected: list[str] = []
    for feature in candidates:
        if not selected or float(candidate_corr.loc[feature, selected].abs().max()) < redundancy_threshold:
            selected.append(feature)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise RuntimeError(f"Only {len(selected)} non-redundant heatmap features found.")

    selected_corr = candidate_corr.loc[selected, selected]
    distance = 1.0 - np.abs(selected_corr.to_numpy())
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    return [selected[index] for index in order], geometry


def plot_heatmap(train: pd.DataFrame, features: list[str]) -> None:
    selected, _ = select_heatmap_features(train, features)
    ordered = selected
    correlation = train[ordered].corr(method="spearman").fillna(0.0)
    correlation_values = correlation.to_numpy(copy=True)
    np.fill_diagonal(correlation_values, 1.0)
    correlation = pd.DataFrame(
        correlation_values, index=correlation.index, columns=correlation.columns
    )
    labels = [feature_label(name) for name in ordered]
    correlation.index = labels
    correlation.columns = labels

    mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)
    annotations = np.full(correlation.shape, "", dtype=object)
    values = correlation.to_numpy()
    strong = (np.abs(values) >= 0.65) & ~mask & ~np.eye(len(values), dtype=bool)
    annotations[strong] = np.vectorize(lambda value: f"{value:.2f}")(values[strong])

    fig, ax = plt.subplots(figsize=(10.9, 9.2))
    sns.heatmap(
        correlation,
        mask=mask,
        cmap=sns.diverging_palette(245, 22, s=82, l=48, as_cmap=True),
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.45,
        linecolor="white",
        annot=annotations,
        fmt="",
        annot_kws={"fontsize": 6.8},
        cbar_kws={
            "label": "Spearman correlation",
            "shrink": 0.76,
            "ticks": [-1, -0.5, 0, 0.5, 1],
        },
        ax=ax,
    )
    centres = np.arange(len(labels), dtype=float) + 0.5
    ax.set_xticks(centres)
    ax.set_yticks(centres)
    ax.set_xticklabels(
        [label.replace('\n', ' ') for label in labels],
        rotation=48,
        ha="right",
        rotation_mode="anchor",
        fontsize=7.8,
    )
    ax.set_yticklabels(labels, rotation=0, fontsize=7.8)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        "Readable correlation map of selected model inputs\n"
        "18 important non-redundant geometry descriptors",
        pad=14,
        fontweight="bold",
    )
    fig.text(
        0.11,
        0.02,
        "Only strong off-diagonal correlations (|ρ| ≥ 0.65) are labelled.",
        color=SLATE,
        fontsize=8.2,
    )
    fig.subplots_adjust(bottom=0.19, top=0.90, left=0.21, right=0.94)
    save_figure(fig, "final_selected_input_heatmap")
    pd.DataFrame(
        {
            "display_order": np.arange(1, len(ordered) + 1),
            "feature": ordered,
            "label": labels,
            "group": ["geometry descriptor"] * len(selected),
        }
    ).to_csv(DERIVED / "final_heatmap_feature_selection.csv", index=False)


def tuned_pipeline(config: dict[str, object]) -> Pipeline:
    values = dict(config)
    values.pop("cv_rmse_for_selection_only", None)
    n_estimators = int(values.pop("n_estimators"))
    subsample_freq = int(values.pop("subsample_freq", 1))
    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        subsample_freq=subsample_freq,
        random_state=SEED,
        n_jobs=1,
        verbosity=-1,
        **values,
    )
    return Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("model", model)]
    )


def bootstrap_oof_r2(
    frame: pd.DataFrame,
    iterations: int,
    seed: int,
) -> tuple[float, float, float]:
    grouped = frame.groupby("geometry_key", sort=True)
    stats = pd.DataFrame(
        {
            "n": grouped.size(),
            "y_sum": grouped["observed"].sum(),
            "y_sq_sum": grouped["observed"].apply(lambda x: float(np.square(x).sum())),
            "sse": grouped.apply(
                lambda x: float(np.square(x["observed"] - x["predicted"]).sum()),
                include_groups=False,
            ),
        }
    )
    n = stats["n"].to_numpy(dtype=float)
    y_sum = stats["y_sum"].to_numpy(dtype=float)
    y_sq_sum = stats["y_sq_sum"].to_numpy(dtype=float)
    sse = stats["sse"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(stats), size=(iterations, len(stats)))
    total_n = n[sample].sum(axis=1)
    total_y = y_sum[sample].sum(axis=1)
    total_y_sq = y_sq_sum[sample].sum(axis=1)
    total_sse = sse[sample].sum(axis=1)
    total_sst = total_y_sq - np.square(total_y) / total_n
    boot = 1.0 - total_sse / total_sst
    point = r2_score(frame["observed"], frame["predicted"])
    return point, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def calculate_learning_curve(
    train: pd.DataFrame,
    features: list[str],
    configurations: dict[tuple[int, str], dict[str, object]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assignments = (
        pd.read_csv(DERIVED / "optuna_nested_oof_predictions.csv")
        [["geometry_key", "outer_fold"]]
        .drop_duplicates()
    )
    if assignments["geometry_key"].duplicated().any():
        raise RuntimeError("A geometry has more than one stored outer-fold assignment.")
    prediction_rows: list[pd.DataFrame] = []
    training_rows: list[dict[str, object]] = []

    for fold in range(1, OUTER_FOLDS + 1):
        valid_keys = set(
            assignments.loc[assignments["outer_fold"].eq(fold), "geometry_key"]
        )
        outer_valid = train[train["geometry_key"].isin(valid_keys)]
        outer_train = train[~train["geometry_key"].isin(valid_keys)]
        train_geometry_count = outer_train["geometry_key"].nunique()
        valid_geometry_count = outer_valid["geometry_key"].nunique()
        if (
            train_geometry_count + valid_geometry_count != train.geometry_key.nunique()
            or valid_geometry_count not in {50, 51}
        ):
            raise RuntimeError(
                f"Fold {fold} has an invalid complete-geometry split: "
                f"{train_geometry_count}/{valid_geometry_count}."
            )
        groups = outer_train["geometry_key"].drop_duplicates().to_numpy()
        ordered_groups = np.random.default_rng(SEED + fold).permutation(groups)
        if len(groups) < max(TRAIN_GEOMETRY_COUNTS):
            raise RuntimeError(
                f"Fold {fold} has only {len(groups)} training geometries."
            )

        for count in TRAIN_GEOMETRY_COUNTS:
            chosen = set(ordered_groups[:count])
            subset = outer_train[outer_train["geometry_key"].isin(chosen)]
            for target in TARGETS:
                model = tuned_pipeline(configurations[(fold, target)])
                model.fit(subset[features], subset[target])
                training_rows.append(
                    {
                        "fold": fold,
                        "target": target,
                        "training_geometries": count,
                        "training_r2": r2_score(
                            subset[target], model.predict(subset[features])
                        ),
                    }
                )
                prediction_rows.append(
                    pd.DataFrame(
                        {
                            "fold": fold,
                            "target": target,
                            "training_geometries": count,
                            "geometry_key": outer_valid["geometry_key"].to_numpy(),
                            "observed": outer_valid[target].to_numpy(dtype=float),
                            "predicted": model.predict(outer_valid[features]),
                        }
                    )
                )
        print(f"learning curve: completed outer fold {fold}/{OUTER_FOLDS}", flush=True)

    predictions = pd.concat(prediction_rows, ignore_index=True)
    training = pd.DataFrame(training_rows)
    predictions.to_csv(DERIVED / "final_learning_curve_oof_predictions.csv", index=False)
    training.to_csv(DERIVED / "final_learning_curve_training_scores.csv", index=False)
    return predictions, training


def summarise_learning_curve(
    predictions: pd.DataFrame,
    training: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for target_index, target in enumerate(TARGETS):
        for count_index, count in enumerate(TRAIN_GEOMETRY_COUNTS):
            part = predictions[
                predictions["target"].eq(target)
                & predictions["training_geometries"].eq(count)
            ]
            point, low, high = bootstrap_oof_r2(
                part,
                BOOTSTRAP_ITERATIONS,
                SEED + 100 * target_index + count_index,
            )
            train_part = training[
                training["target"].eq(target)
                & training["training_geometries"].eq(count)
            ]["training_r2"]
            rows.append(
                {
                    "target": target,
                    "training_geometries": count,
                    "oof_r2": point,
                    "oof_ci_low": low,
                    "oof_ci_high": high,
                    "training_r2_mean": float(train_part.mean()),
                    "training_r2_sd": float(train_part.std(ddof=1)),
                    "outer_folds": OUTER_FOLDS,
                    "oof_geometries": int(part["geometry_key"].nunique()),
                    "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(DERIVED / "final_learning_curve_summary.csv", index=False)
    return summary


def plot_learning_curve(summary: pd.DataFrame, geometry_count: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), sharey=True)
    target_labels = {
        "min_quality": "Minimum quality",
        "avg_quality": "Average quality",
    }
    validation_colours = {"min_quality": BLUE, "avg_quality": TEAL}

    for ax, target in zip(axes, TARGETS, strict=True):
        part = summary[summary["target"].eq(target)].sort_values("training_geometries")
        x = part["training_geometries"].to_numpy(dtype=float)
        validation = part["oof_r2"].to_numpy(dtype=float)
        low = part["oof_ci_low"].to_numpy(dtype=float)
        high = part["oof_ci_high"].to_numpy(dtype=float)
        training = part["training_r2_mean"].to_numpy(dtype=float)
        colour = validation_colours[target]

        ax.fill_between(x, low, high, color=colour, alpha=0.16, linewidth=0)
        ax.plot(
            x,
            validation,
            color=colour,
            marker="o",
            lw=2.0,
            label="Grouped OOF validation (95% CI)",
        )
        ax.plot(
            x,
            training,
            color=SLATE,
            marker="s",
            ms=4.5,
            lw=1.45,
            ls="--",
            label="Mean training score",
        )
        ax.axhline(0, color=GRID, lw=1.0)
        ax.axvline(max(TRAIN_GEOMETRY_COUNTS), color=ORANGE, lw=1.0, ls=":")
        ax.annotate(
            f"OOF $R^2$ = {validation[-1]:.3f}",
            xy=(x[-1], validation[-1]),
            xytext=(-12, 12),
            textcoords="offset points",
            ha="right",
            color=colour,
            fontsize=8.5,
        )
        ax.set_xlim(35, 500)
        ax.set_xticks([50, 100, 150, 200, 300, 400, 450, 500])
        ax.set_xlabel("Training geometries per outer fold")
        ax.set_title(target_labels[target], fontweight="bold")
        ax.grid(True, color=GRID, lw=0.65, alpha=0.65)

    axes[0].set_ylabel("$R^2$")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(
        "Grouped learning curves for minimum and average mesh quality",
        y=0.99,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Every geometry is evaluated out of fold at every point. "
        "Fold-specific Optuna settings never see their outer test fold; the maximum training size is 450, leaving approximately 50 unseen geometries.",
        ha="center",
        color=SLATE,
        fontsize=8.2,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    save_figure(fig, "final_learning_curve_all_geometries")


def main() -> None:
    configure_style()
    train, features = load_inputs()
    configurations = load_nested_outer_configurations()
    geometry_count = int(train["geometry_key"].nunique())
    if geometry_count != 500 or len(train) != 4_500:
        raise RuntimeError(
            f"Expected 500 labelled geometries / 4,500 rows, found "
            f"{geometry_count} / {len(train)}."
        )
    plot_heatmap(train, features)
    predictions, training = calculate_learning_curve(train, features, configurations)
    summary = summarise_learning_curve(predictions, training)
    plot_learning_curve(summary, geometry_count)
    print(f"Wrote final figures to {OUT}")


if __name__ == "__main__":
    main()
