"""Generate the correlation map for the 24 descriptors retained by pruning."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_PROJECT = PROJECT.parent / "Thesis_LaTeX_1_0_Draft"
TRAINING_DATA = (
    SOURCE_PROJECT
    / "data"
    / "source_results"
    / "model_metrics"
    / "quality_training_dataset_used.csv"
)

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
    "feature_small_edge_ratio_lt_0_005_bbox": "Small-edge ratio\n(<0.5% bbox)",
    "feature_small_feature_ratio_to_bbox": "Small-feature ratio\n/ bbox",
    "feature_bbox_dz": "BBox extent z",
    "feature_curved_entity_count": "Curved-entity count",
    "feature_bbox_min_x": "BBox minimum x",
    "feature_bbox_aspect_ratio": "BBox aspect ratio",
    "feature_file_size_bytes": "STEP file size",
    "feature_face_aspect_proxy_mean": "Mean face-aspect\nproxy",
    "feature_bbox_max_z": "BBox maximum z",
    "feature_edge_length_min": "Minimum edge length",
    "feature_face_aspect_proxy_p95": "Face-aspect proxy p95",
    "feature_bbox_min_y": "BBox minimum y",
    "feature_bbox_dx": "BBox extent x",
    "feature_face_area_p10": "Face area p10",
    "feature_edge_length_p90": "Edge length p90",
    "feature_bbox_max_x": "BBox maximum x",
    "feature_face_aspect_proxy_p90": "Face-aspect proxy p90",
    "feature_small_edge_ratio_lt_0_001_bbox": "Small-edge ratio\n(<0.1% bbox)",
    "feature_edge_length_median": "Median edge length",
    "feature_face_area_median": "Median face area",
    "feature_face_area_p90": "Face area p90",
    "feature_face_area_min": "Minimum face area",
    "feature_face_area_max": "Maximum face area",
    "feature_face_aspect_proxy_max": "Maximum face-aspect\nproxy",
}


def main() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "figure.dpi": 150,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    training = pd.read_csv(TRAINING_DATA, low_memory=False)
    geometry = (
        training.sort_values("geometry_key")
        .drop_duplicates("geometry_key")
        .loc[:, FEATURES]
        .replace([np.inf, -np.inf], np.nan)
    )
    correlation = geometry.corr(method="spearman").fillna(0.0)
    distance = 1.0 - np.abs(correlation.to_numpy())
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(linkage(squareform(distance, checks=False), method="average"))
    ordered_features = [FEATURES[index] for index in order]
    correlation = correlation.loc[ordered_features, ordered_features]
    display_labels = [LABELS[feature] for feature in ordered_features]
    correlation.index = display_labels
    correlation.columns = display_labels

    mask = np.triu(np.ones_like(correlation, dtype=bool), k=1)
    values = correlation.to_numpy()
    annotations = np.full(values.shape, "", dtype=object)
    strong = (
        (np.abs(values) >= 0.65)
        & ~mask
        & ~np.eye(len(values), dtype=bool)
    )
    annotations[strong] = np.vectorize(lambda value: f"{value:.2f}")(values[strong])

    fig, ax = plt.subplots(figsize=(9.6, 8.9))
    sns.heatmap(
        correlation,
        mask=mask,
        cmap=sns.diverging_palette(245, 22, s=82, l=48, as_cmap=True),
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.35,
        linecolor="white",
        annot=annotations,
        fmt="",
        annot_kws={"fontsize": 6.2},
        cbar_kws={
            "label": "Spearman correlation",
            "shrink": 0.73,
            "ticks": [-1, -0.5, 0, 0.5, 1],
        },
        ax=ax,
    )
    centres = np.arange(len(display_labels), dtype=float) + 0.5
    ax.set_xticks(centres)
    ax.set_yticks(centres)
    ax.set_xticklabels(
        [label.replace('\n', ' ') for label in display_labels],
        rotation=50,
        ha="right",
        rotation_mode="anchor",
        fontsize=7.2,
    )
    ax.set_yticklabels(display_labels, rotation=0, fontsize=7.2)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        "Correlation map of the compact feature set\n"
        "Top 24 dimensionless descriptors by full-data gain (exploratory)",
        pad=13,
        fontweight="bold",
    )
    fig.text(
        0.13,
        0.018,
        r"Only strong off-diagonal correlations ($|\rho| \geq 0.65$) are labelled.",
        color="#77838F",
        fontsize=8.2,
    )
    fig.subplots_adjust(bottom=0.225, top=0.89, left=0.245, right=0.95)

    for suffix in ("png", "pdf"):
        fig.savefig(
            PROJECT / f"final_selected_input_heatmap_24.{suffix}",
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
