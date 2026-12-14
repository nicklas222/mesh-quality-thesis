"""Generate SHAP setting-preference maps for the thesis conclusion.

The target labels are the out-of-fold Top-1 settings selected separately for
minimum and average quality. Two descriptive LightGBM classifiers per target
reproduce the selected size factor and maximum-refinement level from the descriptive Top-24
geometric descriptors. TreeSHAP then describes which high or low
feature values tend to support each parameter level.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\Users\Lenovo\Desktop\lgbm_mesher_recommender_outputs")
RANKING_DIR = SOURCE / "ranking_metrics"
TMP_DIR = PROJECT / "tmp"

FEATURES = [
    "feature_small_edge_ratio_lt_0_005_bbox",
    "feature_small_feature_ratio_to_bbox",
    "feature_bbox_dz",
    "feature_curved_entity_count",
    "feature_bbox_min_x",
    "feature_bbox_aspect_ratio",
    "feature_file_size_bytes",
    "feature_face_aspect_proxy_mean",
    "feature_bbox_max_z",
    "feature_edge_length_min",
    "feature_face_aspect_proxy_p95",
    "feature_bbox_min_y",
    "feature_bbox_dx",
    "feature_face_area_p10",
    "feature_edge_length_p90",
    "feature_bbox_max_x",
    "feature_face_aspect_proxy_p90",
    "feature_small_edge_ratio_lt_0_001_bbox",
    "feature_edge_length_median",
    "feature_face_area_median",
    "feature_face_area_p90",
    "feature_face_area_min",
    "feature_face_area_max",
    "feature_face_aspect_proxy_max",
]

LABELS = {
    "feature_small_edge_ratio_lt_0_005_bbox": "Small-edge ratio (<0.5% bbox)",
    "feature_small_feature_ratio_to_bbox": "Small-feature ratio / bbox",
    "feature_bbox_dz": "Bounding-box extent z",
    "feature_curved_entity_count": "Curved-entity count",
    "feature_bbox_min_x": "Bounding-box minimum x",
    "feature_bbox_aspect_ratio": "Bounding-box aspect ratio",
    "feature_file_size_bytes": "STEP file size",
    "feature_face_aspect_proxy_mean": "Mean face-aspect proxy",
    "feature_bbox_max_z": "Bounding-box maximum z",
    "feature_edge_length_min": "Minimum edge length",
    "feature_face_aspect_proxy_p95": "Face-aspect proxy p95",
    "feature_bbox_min_y": "Bounding-box minimum y",
    "feature_bbox_dx": "Bounding-box extent x",
    "feature_face_area_p10": "Face area p10",
    "feature_edge_length_p90": "Edge length p90",
    "feature_bbox_max_x": "Bounding-box maximum x",
    "feature_face_aspect_proxy_p90": "Face-aspect proxy p90",
    "feature_small_edge_ratio_lt_0_001_bbox": "Small-edge ratio (<0.1% bbox)",
    "feature_edge_length_median": "Median edge length",
    "feature_face_area_median": "Median face area",
    "feature_face_area_p90": "Face area p90",
    "feature_face_area_min": "Minimum face area",
    "feature_face_area_max": "Maximum face area",
    "feature_face_aspect_proxy_max": "Maximum face-aspect proxy",
}

PARAMETERS = {
    "size_factor": ["0.5", "1.0", "2.0"],
    "maximum_refinement": ["5.0", "10.0", "20.0"],
}


def classifier() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=140,
        learning_rate=0.045,
        num_leaves=15,
        max_depth=5,
        min_child_samples=15,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        verbosity=-1,
        n_jobs=1,
        random_state=42,
    )


def load_target(target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = (
        RANKING_DIR
        / f"ranking_recommendations_all_candidates_{target}_quality_only.csv"
    )
    data = pd.read_csv(source, low_memory=False)
    complete = data.groupby("geometry_key")["geometry_key"].transform("size") == 9
    top = (
        data.loc[complete & (data["rank_predicted"] == 1)]
        .drop_duplicates("geometry_key")
        .sort_values("geometry_key")
        .reset_index(drop=True)
    )
    if len(top) != 500:
        raise ValueError(f"Expected 500 complete geometry grids, found {len(top)}")
    features = top[FEATURES].replace([np.inf, -np.inf], np.nan)
    return top, features


def shap_scores(
    features: pd.DataFrame,
    labels: pd.Series,
    parameter: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    labels = labels.astype(str)
    class_counts = labels.value_counts()
    if len(class_counts) == 1:
        rows = [{"parameter": parameter, "feature": feature, "setting": str(setting),
                 "mean_abs_shap": 0.0, "feature_shap_spearman": 0.0, "directional_shap": 0.0}
                for feature in FEATURES for setting in class_counts.index]
        return pd.DataFrame(rows), {"accuracy": float("nan"), "balanced_accuracy": float("nan"),
                                    "cv_n_splits": 0, "constant_selected_setting": str(class_counts.index[0])}
    n_splits = min(5, int(class_counts.min()))
    if n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        predictions = cross_val_predict(classifier(), features, labels, cv=cv, n_jobs=1)
    else:
        predictions = None
    metrics = {
        "accuracy": accuracy_score(labels, predictions) if predictions is not None else float("nan"),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions) if predictions is not None else float("nan"),
        "cv_n_splits": n_splits if n_splits >= 2 else 0,
        "class_counts": str(class_counts.to_dict()),
    }

    model = classifier().fit(features, labels)
    values = np.asarray(shap.TreeExplainer(model)(features).values)
    if values.ndim == 2 and len(model.classes_) == 2:
        values = np.stack([-values, values], axis=2)
    if values.ndim != 3:
        raise ValueError(f"Unexpected SHAP shape: {values.shape}")
    if values.shape[2] != len(model.classes_):
        values = np.moveaxis(values, 0, 2)

    rows: list[dict[str, object]] = []
    for feature_index, feature in enumerate(FEATURES):
        feature_values = features[feature].to_numpy(dtype=float)
        for class_index, setting in enumerate(model.classes_):
            contributions = values[:, feature_index, class_index]
            valid = np.isfinite(feature_values) & np.isfinite(contributions)
            if valid.sum() < 3:
                correlation = 0.0
            else:
                correlation = float(
                    spearmanr(
                        feature_values[valid], contributions[valid]
                    ).statistic
                )
                if not np.isfinite(correlation):
                    correlation = 0.0
            mean_absolute_shap = float(np.mean(np.abs(contributions)))
            rows.append(
                {
                    "parameter": parameter,
                    "feature": feature,
                    "setting": str(setting),
                    "mean_abs_shap": mean_absolute_shap,
                    "feature_shap_spearman": correlation,
                    "directional_shap": correlation * mean_absolute_shap,
                }
            )
    return pd.DataFrame(rows), metrics


def annotations(values: pd.DataFrame) -> np.ndarray:
    result = np.full(values.shape, "", dtype=object)
    array = values.to_numpy()
    for row in range(array.shape[0]):
        for column in range(array.shape[1]):
            value = array[row, column]
            if value >= 0.50:
                result[row, column] = "↑↑"
            elif value >= 0.20:
                result[row, column] = "↑"
            elif value <= -0.50:
                result[row, column] = "↓↓"
            elif value <= -0.20:
                result[row, column] = "↓"
            else:
                result[row, column] = "·"
    return result


def make_figure(target: str) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    top, features = load_target(target)
    all_scores: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    for parameter in PARAMETERS:
        scores, metrics = shap_scores(features, top[parameter], parameter)
        scores.insert(0, "target", target)
        all_scores.append(scores)
        metric_rows.append(
            {"target": target, "parameter": parameter, **metrics}
        )
    scores = pd.concat(all_scores, ignore_index=True)

    ranking = (
        scores.groupby("feature")["directional_shap"]
        .apply(lambda values: np.abs(values).sum())
        .sort_values(ascending=False)
    )
    selected = ranking.head(12).index.tolist()

    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.4,
            "axes.titlesize": 11,
            "figure.dpi": 150,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    cmap = LinearSegmentedColormap.from_list(
        "setting_tendency", ["#B97846", "#F7F4EF", "#208F83"]
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(11.5, 8.2),
        gridspec_kw={"width_ratios": [1, 1], "wspace": 0.07},
        sharey=True,
    )

    target_title = "Minimum quality" if target == "min" else "Average quality"
    for axis_index, (parameter, order) in enumerate(PARAMETERS.items()):
        panel = (
            scores.loc[
                scores["parameter"].eq(parameter)
                & scores["feature"].isin(selected)
            ]
            .pivot(index="feature", columns="setting", values="directional_shap")
            .reindex(index=selected, columns=order)
            .fillna(0.0)
        )
        scale = float(np.max(np.abs(panel.to_numpy())))
        normalised = panel / scale if scale else panel
        normalised.index = [LABELS[feature] for feature in normalised.index]
        display_columns = [value.replace(".0", "") for value in order]
        normalised.columns = display_columns

        sns.heatmap(
            normalised,
            ax=axes[axis_index],
            cmap=cmap,
            vmin=-1,
            vmax=1,
            center=0,
            linewidths=0.8,
            linecolor="white",
            annot=annotations(normalised),
            fmt="",
            annot_kws={"fontsize": 10, "fontweight": "bold"},
            cbar=False,
            square=False,
        )
        axes[axis_index].set_xlabel(
            "Parameter level",
            labelpad=8,
        )
        axes[axis_index].set_ylabel("")
        axes[axis_index].set_title(
            "Size factor" if parameter == "size_factor" else "Maximum refinement",
            pad=9,
            fontweight="bold",
        )
        axes[axis_index].tick_params(axis="x", rotation=0, length=0)
        axes[axis_index].tick_params(axis="y", rotation=0, length=0, labelsize=9.5)
        if axis_index == 1:
            axes[axis_index].tick_params(labelleft=False)

    fig.suptitle(
        f"SHAP setting-preference map: {target_title}",
        x=0.52,
        y=0.98,
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.52,
        0.925,
        "High feature values: teal favours the setting; orange opposes it.\n"
        "Scores are normalised within each parameter panel.",
        ha="center",
        va="top",
        fontsize=8.7,
        color="#5F6B73",
    )
    fig.text(
        0.52,
        0.03,
        "Arrows show directional strength (↑/↑↑ support, ↓/↓↓ oppose); dots indicate weak tendencies.\n"
        "Descriptive classifier explanations of OOF-selected settings; panel scales differ.",
        ha="center",
        fontsize=8.5,
        color="#5F6B73",
    )
    fig.subplots_adjust(left=0.34, right=0.98, top=0.845, bottom=0.13)

    stem = f"shap_setting_preference_{target}_quality"
    for suffix in ("png", "pdf"):
        fig.savefig(
            PROJECT / f"{stem}.{suffix}",
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    return scores, metric_rows


def main() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    score_tables: list[pd.DataFrame] = []
    metrics: list[dict[str, object]] = []
    for target in ("min", "avg"):
        scores, target_metrics = make_figure(target)
        score_tables.append(scores)
        metrics.extend(target_metrics)
    pd.concat(score_tables, ignore_index=True).to_csv(
        TMP_DIR / "shap_setting_preference_scores.csv", index=False
    )
    pd.DataFrame(metrics).to_csv(
        TMP_DIR / "shap_setting_surrogate_metrics.csv", index=False
    )
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
