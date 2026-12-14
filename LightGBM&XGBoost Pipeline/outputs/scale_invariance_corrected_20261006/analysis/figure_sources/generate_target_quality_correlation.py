"""Generate the target-correlation figure used in Section 6.1."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
DATA_CANDIDATES = (
    Path.home()
    / "Desktop"
    / "Thesis_LaTeX_1_0_Draft"
    / "data"
    / "source_results"
    / "model_metrics"
    / "quality_training_dataset_used.csv",
    Path.home()
    / "Desktop"
    / "lgbm_mesher_recommender_outputs"
    / "model_metrics"
    / "quality_training_dataset_used.csv",
)


def load_complete_dataset() -> pd.DataFrame:
    source = next((path for path in DATA_CANDIDATES if path.exists()), None)
    if source is None:
        raise FileNotFoundError("The quality training dataset could not be located.")

    data = pd.read_csv(
        source,
        usecols=["geometry_key", "min_quality", "avg_quality"],
    ).dropna()

    # Section 6.1 evaluates the 500 geometries for which all nine settings exist.
    complete_keys = data.groupby("geometry_key").size()
    complete_keys = complete_keys[complete_keys.eq(9)].index
    return data[data["geometry_key"].isin(complete_keys)].copy()


def main() -> None:
    data = load_complete_dataset()
    rho, _ = spearmanr(data["min_quality"], data["avg_quality"])

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
        }
    )
    fig, ax = plt.subplots(figsize=(7.3, 4.5))
    density = ax.hexbin(
        data["min_quality"],
        data["avg_quality"],
        gridsize=43,
        mincnt=1,
        cmap="Blues",
        norm=LogNorm(),
        linewidths=0.2,
    )
    colorbar = fig.colorbar(density, ax=ax, pad=0.02)
    colorbar.set_label("Number of mesh runs (log scale)")

    ax.text(
        0.035,
        0.955,
        rf"Spearman $\rho = {rho:.3f}$ ($n = {len(data):,}$)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "0.75"},
    )
    ax.set(
        title="Association between the two regression targets",
        xlabel="Observed minimum mesh quality",
        ylabel="Observed average mesh quality",
        xlim=(0.0, 0.40),
        ylim=(0.0, 0.70),
    )
    ax.grid(color="0.84", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()

    for suffix in ("png", "pdf"):
        fig.savefig(ROOT / f"target_quality_spearman.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
