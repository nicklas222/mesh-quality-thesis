"""Compare removed geometric descriptors with the retained 24-feature set."""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_PROJECT = PROJECT.parent / "Thesis_LaTeX_1_0_Draft"
TRAINING_DATA = (
    SOURCE_PROJECT
    / "data"
    / "source_results"
    / "model_metrics"
    / "quality_training_dataset_used.csv"
)
GAIN_DATA = SOURCE_PROJECT / "analysis" / "derived" / "combined_optuna_gain_order.csv"

RETAINED = [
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

SPECIAL_LABELS = {
    "bbox_dx": "BBox extent x",
    "bbox_dy": "BBox extent y",
    "bbox_dz": "BBox extent z",
    "bbox_diag": "BBox diagonal",
    "bbox_aspect_ratio": "BBox aspect ratio",
    "bbox_max_x": "BBox maximum x",
    "bbox_max_y": "BBox maximum y",
    "bbox_max_z": "BBox maximum z",
    "bbox_min_x": "BBox minimum x",
    "bbox_min_y": "BBox minimum y",
    "bbox_min_z": "BBox minimum z",
    "file_size_bytes": "STEP file size",
    "geometry_noise_floor": "Geometry noise floor",
    "small_feature_size_estimate": "Small-feature size estimate",
    "small_feature_ratio_to_bbox": "Small-feature ratio / BBox",
    "small_edge_count_lt_0_001_bbox": "Small-edge count (<0.1% BBox)",
    "small_edge_ratio_lt_0_001_bbox": "Small-edge ratio (<0.1% BBox)",
    "small_edge_count_lt_0_005_bbox": "Small-edge count (<0.5% BBox)",
    "small_edge_ratio_lt_0_005_bbox": "Small-edge ratio (<0.5% BBox)",
    "small_face_count_lt_0_0001_bbox_area": "Small-face count (<0.01% BBox area)",
    "small_face_ratio_lt_0_0001_bbox_area": "Small-face ratio (<0.01% BBox area)",
    "degenerate_edge_count_lt_noise_floor": "Degenerate-edge count below noise floor",
    "degenerate_edge_ratio_lt_noise_floor": "Degenerate-edge ratio below noise floor",
    "curved_entity_count": "Curved-entity count",
    "curved_entity_ratio": "Curved-entity ratio",
    "surface_area": "Surface area",
    "volume": "Volume",
}


def feature_label(feature: str) -> str:
    """Turn a pipeline column name into a concise plot label."""
    raw = feature.removeprefix("feature_")
    if raw in SPECIAL_LABELS:
        return SPECIAL_LABELS[raw]

    raw = raw.replace("freecad_curve_", "Curve: ")
    raw = raw.replace("freecad_surface_", "Surface: ")
    replacements = {
        "bsplinecurve": "B-spline curve",
        "bsplinesurface": "B-spline surface",
        "offsetsurface": "offset surface",
        "surfaceofextrusion": "extrusion surface",
        "surfaceofrevolution": "revolution surface",
        "effective_face_area": "effective face area",
        "effective_edge_length": "effective edge length",
        "face_aspect_proxy": "face-aspect proxy",
        "face_area": "face area",
        "edge_length": "edge length",
        "circle_radius": "circle radius",
        "cylinder_radius": "cylinder radius",
        "p01": "p1",
        "p05": "p5",
        "p10": "p10",
        "p90": "p90",
        "p95": "p95",
        "p99": "p99",
    }
    for old, new in replacements.items():
        raw = raw.replace(old, new)
    raw = re.sub(r"_+", " ", raw).strip()
    raw = raw.replace(" count", " count")
    return raw[0].upper() + raw[1:]


def calculate_overlap() -> pd.DataFrame:
    training = pd.read_csv(TRAINING_DATA, low_memory=False)
    geometry = (
        training.sort_values("geometry_key")
        .drop_duplicates("geometry_key")
        .replace([np.inf, -np.inf], np.nan)
    )
    gain = pd.read_csv(GAIN_DATA)
    gain_map = gain.set_index("feature")["mean_normalised_gain"].to_dict()
    descriptors = [name for name in gain["feature"] if name.startswith("feature_")]

    missing_retained = sorted(set(RETAINED) - set(geometry.columns))
    if missing_retained:
        raise ValueError(f"Retained descriptors missing from training data: {missing_retained}")

    records = []
    for removed in descriptors:
        if removed in RETAINED or removed not in geometry.columns:
            continue
        correlations = geometry[RETAINED].corrwith(geometry[removed], method="spearman")
        correlations = correlations.dropna()
        if correlations.empty:
            records.append(
                {
                    "removed": removed,
                    "retained_partner": "",
                    "spearman_rho": np.nan,
                    "absolute_rho": np.nan,
                    "mean_normalised_gain": gain_map.get(removed, np.nan),
                    "non_missing_geometries": int(geometry[removed].notna().sum()),
                }
            )
            continue
        partner = correlations.abs().idxmax()
        rho = float(correlations[partner])
        records.append(
            {
                "removed": removed,
                "retained_partner": partner,
                "spearman_rho": rho,
                "absolute_rho": abs(rho),
                "mean_normalised_gain": gain_map.get(removed, np.nan),
                "non_missing_geometries": int(geometry[removed].notna().sum()),
            }
        )

    result = pd.DataFrame(records)
    result["removed_label"] = result["removed"].map(feature_label)
    result["retained_label"] = result["retained_partner"].map(
        lambda value: feature_label(value) if value else "Not estimable"
    )
    result.to_csv(PROJECT / "tmp" / "removed_descriptor_overlap.csv", index=False)
    return result


def plot_extremes(overlap: pd.DataFrame) -> None:
    measurable = overlap.dropna(subset=["absolute_rho"]).copy()
    high = measurable.nlargest(18, "absolute_rho").sort_values("absolute_rho")
    low = measurable.nsmallest(18, "absolute_rho").sort_values("absolute_rho", ascending=False)

    fig, axes = plt.subplots(2, 1, figsize=(10.8, 13.0), sharex=True)
    palette = ["#263746", "#B06F42"]
    titles = [
        "A  Strongest overlap with the retained set",
        "B  Lowest overlap with the retained set",
    ]

    for ax, data, color, title in zip(axes, [high, low], palette, titles):
        y = np.arange(len(data))
        ax.barh(y, data["absolute_rho"], color=color, height=0.62, alpha=0.92)
        labels = [
            f"{removed}\nclosest retained: {retained}"
            for removed, retained in zip(data["removed_label"], data["retained_label"])
        ]
        ax.set_yticks(y, labels=labels)
        ax.set_xlim(0, 1.04)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.grid(axis="x", color="#D9DEE3", linewidth=0.7)
        ax.axvline(0.80, color="#63717D", linewidth=1.0, linestyle="--")
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=10)
        ax.tick_params(axis="y", labelsize=7.4, length=0, pad=5)
        ax.tick_params(axis="x", labelsize=8.5)
        for position, (_, row) in enumerate(data.iterrows()):
            sign_value = f"{row['spearman_rho']:+.2f}"
            if row["absolute_rho"] >= 0.82:
                text_x = row["absolute_rho"] - 0.018
                text_align = "right"
                text_color = "white"
            else:
                text_x = row["absolute_rho"] + 0.018
                text_align = "left"
                text_color = "#263746"
            ax.text(
                text_x,
                position,
                sign_value,
                va="center",
                ha=text_align,
                fontsize=7.5,
                color=text_color,
            )
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#75818C")

    axes[-1].set_xlabel(r"Maximum absolute Spearman correlation, $|\rho|$")

    fig.suptitle(
        "Removed geometric descriptors and their closest retained counterpart",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.948,
        "Ranked against the 24 descriptors retained at the best staged-pruning result",
        ha="center",
        fontsize=10,
        color="#596673",
    )
    fig.text(
        0.5,
        0.012,
        "Spearman correlations over 501 geometries. Low overlap is not evidence of redundancy; "
        "those descriptors were removed because staged importance pruning found little incremental value.",
        ha="center",
        fontsize=8.3,
        color="#596673",
    )
    fig.subplots_adjust(left=0.34, right=0.975, bottom=0.065, top=0.925, hspace=0.22)
    fig.savefig(
        PROJECT / "removed_descriptor_overlap_extremes.png",
        dpi=360,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_profile(overlap: pd.DataFrame) -> None:
    measurable = overlap.dropna(subset=["absolute_rho"]).sort_values(
        "absolute_rho", ascending=False
    )
    values = measurable["absolute_rho"].to_numpy()
    ranks = np.arange(1, len(values) + 1)
    strong_count = int((values >= 0.80).sum())
    moderate_count = int(((values >= 0.50) & (values < 0.80)).sum())
    limited_count = int((values < 0.50).sum())

    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    ax.axhspan(0.80, 1.02, color="#DCE8E4", alpha=0.8)
    ax.axhspan(0.50, 0.80, color="#E9EDF0", alpha=0.8)
    ax.axhspan(0.00, 0.50, color="#F4E8DE", alpha=0.8)
    ax.plot(ranks, values, color="#263746", linewidth=1.4)
    point_colors = np.where(
        values >= 0.80,
        "#1B8A7A",
        np.where(values >= 0.50, "#63717D", "#B06F42"),
    )
    ax.scatter(ranks, values, c=point_colors, s=22, zorder=3, edgecolors="white", linewidths=0.35)
    ax.axhline(0.80, color="#1B8A7A", linewidth=1.0, linestyle="--")
    ax.axhline(0.50, color="#B06F42", linewidth=1.0, linestyle="--")
    ax.set_xlim(0, len(values) + 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Removed descriptors, ranked from highest to lowest overlap")
    ax.set_ylabel(r"Maximum $|\rho|$ with any retained descriptor")
    fig.suptitle(
        "Overlap profile of all removed geometric descriptors",
        x=0.10,
        y=0.965,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.10,
        0.905,
        "Each point represents one removed descriptor and its closest match among the retained 24",
        fontsize=9.5,
        color="#596673",
    )
    ax.text(
        len(values) * 0.985,
        0.91,
        f"Strong overlap (>=0.80): {strong_count}",
        ha="right",
        va="center",
        fontsize=9,
        color="#245E54",
    )
    ax.text(
        len(values) * 0.985,
        0.65,
        f"Moderate overlap (0.50-0.79): {moderate_count}",
        ha="right",
        va="center",
        fontsize=9,
        color="#4D5964",
    )
    ax.text(
        len(values) * 0.985,
        0.24,
        f"Limited overlap (<0.50): {limited_count}",
        ha="right",
        va="center",
        fontsize=9,
        color="#8A5435",
    )
    ax.grid(axis="x", color="#D9DEE3", linewidth=0.55)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#75818C")
    ax.spines["bottom"].set_color("#75818C")
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.83)
    fig.savefig(
        PROJECT / "removed_descriptor_overlap_profile.png",
        dpi=360,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_redundant_replacements(overlap: pd.DataFrame) -> None:
    """List every removed descriptor with a strong retained substitute."""
    redundant = (
        overlap[overlap["absolute_rho"] >= 0.80]
        .sort_values(["retained_label", "absolute_rho", "removed_label"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    y = np.arange(len(redundant))
    labels = [
        f"{removed}  ->  {retained}"
        for removed, retained in zip(redundant["removed_label"], redundant["retained_label"])
    ]

    fig, ax = plt.subplots(figsize=(11.6, 14.5))
    ax.barh(
        y,
        redundant["absolute_rho"] - 0.80,
        left=0.80,
        color="#1B8A7A",
        height=0.64,
        alpha=0.94,
    )
    ax.set_yticks(y, labels=labels)
    ax.invert_yaxis()
    ax.set_xlim(0.795, 1.018)
    ax.set_xticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel(r"Absolute Spearman correlation with the retained substitute, $|\rho|$")
    ax.set_title(
        "Removed descriptors whose information is represented in the retained set",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        pad=34,
    )
    ax.text(
        0,
        1.012,
        r"All 54 removed descriptors with maximum $|\rho| \geq 0.80$ against the retained 24",
        transform=ax.transAxes,
        fontsize=9.5,
        color="#596673",
    )
    ax.axvline(0.80, color="#63717D", linewidth=1.0, linestyle="--")
    ax.grid(axis="x", color="#D9DEE3", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=6.6, length=0, pad=5)
    ax.tick_params(axis="x", labelsize=8.5)
    for position, (_, row) in enumerate(redundant.iterrows()):
        value = row["absolute_rho"]
        label = f"{row['spearman_rho']:+.2f}"
        if value >= 0.86:
            ax.text(
                value - 0.003,
                position,
                label,
                ha="right",
                va="center",
                fontsize=6.5,
                color="white",
            )
        else:
            ax.text(
                value + 0.002,
                position,
                label,
                ha="left",
                va="center",
                fontsize=6.5,
                color="#263746",
            )
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#75818C")
    fig.text(
        0.50,
        0.018,
        "Left: removed descriptor. Right: closest descriptor retained in the 24-feature set.",
        ha="center",
        fontsize=8.3,
        color="#596673",
    )
    fig.subplots_adjust(left=0.51, right=0.975, bottom=0.065, top=0.91)
    fig.savefig(
        PROJECT / "removed_descriptors_information_replaced.png",
        dpi=360,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_low_incremental_value(overlap: pd.DataFrame) -> None:
    """List removed descriptors without a strong retained substitute."""
    low_value = (
        overlap[overlap["absolute_rho"] < 0.80]
        .sort_values(["mean_normalised_gain", "absolute_rho"], ascending=[False, False])
        .reset_index(drop=True)
    )
    gain = pd.read_csv(GAIN_DATA)
    retained_gain = gain[gain["feature"].isin(RETAINED)]["mean_normalised_gain"]
    retained_floor_pct = 100.0 * float(retained_gain.min())
    gain_pct = 100.0 * low_value["mean_normalised_gain"].fillna(0.0)
    y = np.arange(len(low_value))

    fig, ax = plt.subplots(figsize=(10.8, 12.8))
    ax.barh(y, gain_pct, color="#B06F42", height=0.64, alpha=0.94)
    ax.set_yticks(y, labels=low_value["removed_label"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(0.98, retained_floor_pct * 1.12))
    ax.set_xlabel("Mean normalised LightGBM gain (%)")
    ax.set_title(
        "Removed descriptors without a strong retained substitute",
        loc="left",
        fontsize=13.5,
        fontweight="bold",
        pad=34,
    )
    ax.text(
        0,
        1.012,
        r"All 45 descriptors with maximum $|\rho| < 0.80$; removal follows low incremental model utility",
        transform=ax.transAxes,
        fontsize=9.5,
        color="#596673",
    )
    ax.axvline(retained_floor_pct, color="#263746", linewidth=1.1, linestyle="--")
    ax.text(
        retained_floor_pct,
        1.002,
        f" least-important retained descriptor: {retained_floor_pct:.2f}% ",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=8.1,
        color="#263746",
    )
    ax.grid(axis="x", color="#D9DEE3", linewidth=0.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=7.0, length=0, pad=5)
    ax.tick_params(axis="x", labelsize=8.5)
    for position, (_, row) in enumerate(low_value.iterrows()):
        value = 100.0 * float(row["mean_normalised_gain"] or 0.0)
        label = rf"max $|\rho|$={row['absolute_rho']:.2f}"
        if value >= retained_floor_pct * 0.72:
            ax.text(
                value - 0.012,
                position,
                label,
                ha="right",
                va="center",
                fontsize=6.5,
                color="white",
            )
        else:
            ax.text(
                value + 0.012,
                position,
                label,
                ha="left",
                va="center",
                fontsize=6.5,
                color="#263746",
            )
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#75818C")
    fig.text(
        0.50,
        0.018,
        "No descriptor in this group has a strong replacement among the retained 24; all rank below the retained gain threshold.",
        ha="center",
        fontsize=8.3,
        color="#596673",
    )
    fig.subplots_adjust(left=0.36, right=0.975, bottom=0.065, top=0.91)
    fig.savefig(
        PROJECT / "removed_descriptors_low_incremental_value.png",
        dpi=360,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "figure.dpi": 150,
            "savefig.dpi": 360,
        }
    )
    (PROJECT / "tmp").mkdir(exist_ok=True)
    overlap = calculate_overlap()
    plot_extremes(overlap)
    plot_profile(overlap)
    plot_redundant_replacements(overlap)
    plot_low_incremental_value(overlap)

    measurable = overlap.dropna(subset=["absolute_rho"])
    print(f"Retained descriptors: {len(RETAINED)}")
    print(f"Removed descriptors: {len(overlap)}")
    print(f"Measurable correlations: {len(measurable)}")
    print(f"Strong overlap (>=0.80): {(measurable['absolute_rho'] >= 0.80).sum()}")
    print(f"Limited overlap (<0.50): {(measurable['absolute_rho'] < 0.50).sum()}")


if __name__ == "__main__":
    main()
