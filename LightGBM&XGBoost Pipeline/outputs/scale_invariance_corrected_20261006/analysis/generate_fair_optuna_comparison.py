"""Generate the primary, comparator-consistent Optuna evaluation figures.

The ten-fold nested grouped out-of-fold evaluation is the primary evidence.
The previously inspected 50-geometry holdout is retained only as a labelled
sensitivity analysis.  Fixed 600 is a legacy reference; fixed parameters with
CV-selected boosting rounds are the primary tuning comparator.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "analysis" / "derived"
MAX_DIR = ROOT / "analysis" / "optuna_max"
PRIMARY_DB = ROOT / "analysis" / "optuna" / "optuna_studies_v3.db"
DEFAULT_OUTPUT = ROOT / "figures" / "results"

TARGETS = ("min_quality", "avg_quality")
TARGET_LABELS = {
    "min_quality": "Minimum quality",
    "avg_quality": "Average quality",
}
MODELS = ("fixed", "fixed_cv_rounds", "optuna")
MODEL_LABELS = {
    "fixed": "Fixed 600 (legacy)",
    "fixed_600": "Fixed 600 (legacy)",
    "fixed_cv_rounds": "Fixed + CV rounds (primary)",
    "optuna": "Optuna",
}
MODEL_COLOURS = {
    "fixed": "#D55E00",
    "fixed_600": "#D55E00",
    "fixed_cv_rounds": "#009E73",
    "optuna": "#0072B2",
}
MODEL_MARKERS = {"fixed": "s", "fixed_600": "s", "fixed_cv_rounds": "D", "optuna": "o"}
PREDICTION_PREFIXES = {
    "fixed": "fixed_pred_",
    "fixed_600": "fixed_pred_",
    "fixed_cv_rounds": "cv_fixed_pred_",
    "optuna": "pred_",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def validate_primary_run() -> dict[str, object]:
    audit_path = DERIVED / "optuna_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if int(audit.get("study_protocol_version", -1)) < 3:
        raise RuntimeError("Primary nested evaluation is not protocol version 3.")
    if int(audit.get("outer_folds", -1)) != 10:
        raise RuntimeError("Expected the corrected ten-fold outer evaluation.")
    if int(audit.get("nested_sampled_trials_per_outer_fold_and_target", -1)) < 50:
        raise RuntimeError("Expected at least 50 sampled trials per outer study.")
    with sqlite3.connect(PRIMARY_DB) as connection:
        rows = connection.execute(
            """
            SELECT s.study_name,
                   COUNT(t.trial_id) AS total_trials,
                   SUM(CASE WHEN t.state IN ('COMPLETE', 'PRUNED') THEN 1 ELSE 0 END)
                     AS terminal_trials,
                   SUM(CASE WHEN t.state IN ('RUNNING', 'WAITING', 'FAIL') THEN 1 ELSE 0 END)
                     AS invalid_trials
            FROM studies AS s
            JOIN trials AS t ON t.study_id = s.study_id
            WHERE s.study_name LIKE 'nested_%_outer_%'
            GROUP BY s.study_id
            """
        ).fetchall()
    if len(rows) != 20:
        raise RuntimeError(f"Expected 20 nested studies, found {len(rows)}.")
    # Disk-full interrupted trials are explicitly recorded and replaced; they
    # must never count toward the 50 successfully evaluated/pruned candidates.
    import optuna
    allowed_failures = {}
    for row in rows:
        study = optuna.load_study(study_name=row[0], storage='sqlite:///' + PRIMARY_DB.as_posix())
        recorded = set(study.user_attrs.get('interrupted_disk_full_trial_numbers', []))
        failed = {t.number for t in study.trials if t.state == optuna.trial.TrialState.FAIL}
        if failed - recorded:
            raise RuntimeError(f'Unexplained failed trials: {row[0]} {failed-recorded}')
        allowed_failures[row[0]] = len(failed)
    invalid = [row for row in rows if row[2] < 51 or row[1]-allowed_failures[row[0]] != row[2] or row[3] != allowed_failures[row[0]]]
    if invalid:
        raise RuntimeError(f"Nested studies are incomplete or invalid: {invalid}")
    return audit


def validate_primary_outputs(
    prediction: pd.DataFrame,
    pooled: pd.DataFrame,
    folds: pd.DataFrame,
    audit: dict[str, object],
) -> None:
    expected_prediction_columns = [
        f"{prefix}{target}"
        for prefix in ("fixed_pred_", "cv_fixed_pred_", "pred_")
        for target in TARGETS
    ]
    if len(prediction) != int(audit["rows"]):
        raise RuntimeError("OOF prediction row count does not match the audit.")
    if prediction.geometry_key.nunique() != int(audit["geometries"]):
        raise RuntimeError("OOF geometry count does not match the audit.")
    if prediction[expected_prediction_columns].isna().any().any():
        raise RuntimeError("OOF predictions contain missing model outputs.")
    if prediction.groupby("geometry_key").outer_fold.nunique().max() != 1:
        raise RuntimeError("At least one geometry crosses outer folds.")
    if set(prediction.outer_fold.unique()) != set(range(1, 11)):
        raise RuntimeError("OOF predictions do not cover all ten outer folds.")
    expected_pairs = {(model, target) for model in MODELS for target in TARGETS}
    if set(map(tuple, pooled[["model", "target"]].to_numpy())) != expected_pairs:
        raise RuntimeError("Pooled metric table is incomplete.")
    if len(folds) != 10 * len(expected_pairs):
        raise RuntimeError("Fold metric table is incomplete.")


def grouped_statistics(
    prediction: pd.DataFrame,
    target: str,
    models: tuple[str, ...],
) -> dict[str, np.ndarray]:
    grouped = prediction.groupby("geometry_key", sort=True)
    n = grouped.size().to_numpy(dtype=float)
    y_sum = grouped[target].sum().to_numpy(dtype=float)
    y_sq_sum = grouped[target].apply(lambda values: float(np.square(values).sum())).to_numpy()
    result = {"n": n, "y_sum": y_sum, "y_sq_sum": y_sq_sum}
    for model in models:
        error_column = prediction[target] - prediction[f"{PREDICTION_PREFIXES[model]}{target}"]
        working = prediction.assign(_squared_error=np.square(error_column))
        result[f"sse_{model}"] = (
            working.groupby("geometry_key", sort=True)["_squared_error"]
            .sum()
            .to_numpy(dtype=float)
        )
    return result


def bootstrap_predictions(
    prediction: pd.DataFrame,
    context: str,
    models: tuple[str, ...],
    iterations: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    absolute_rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    comparator_models = tuple(model for model in models if model != "optuna")

    for target_index, target in enumerate(TARGETS):
        stats = grouped_statistics(prediction, target, models)
        group_count = len(stats["n"])
        rmse_values = {model: np.empty(iterations) for model in models}
        r2_values = {model: np.empty(iterations) for model in models}
        for iteration in range(iterations):
            sampled = rng.integers(0, group_count, size=group_count)
            weights = np.bincount(sampled, minlength=group_count).astype(float)
            total_n = float(weights @ stats["n"])
            total_y = float(weights @ stats["y_sum"])
            total_y_sq = float(weights @ stats["y_sq_sum"])
            sst = total_y_sq - total_y**2 / total_n
            for model in models:
                sse = float(weights @ stats[f"sse_{model}"])
                rmse_values[model][iteration] = math.sqrt(sse / total_n)
                r2_values[model][iteration] = 1.0 - sse / sst

        for model in models:
            for metric, values in (("rmse", rmse_values[model]), ("r2", r2_values[model])):
                absolute_rows.append(
                    {
                        "context": context,
                        "target": target,
                        "model": model,
                        "metric": metric,
                        "bootstrap_mean": float(values.mean()),
                        "ci_low": float(np.quantile(values, 0.025)),
                        "ci_high": float(np.quantile(values, 0.975)),
                        "iterations": iterations,
                    }
                )
        for comparator in comparator_models:
            for metric, tuned, baseline in (
                ("rmse", rmse_values["optuna"], rmse_values[comparator]),
                ("r2", r2_values["optuna"], r2_values[comparator]),
            ):
                values = tuned - baseline
                total_n = float(stats["n"].sum())
                total_y = float(stats["y_sum"].sum())
                total_y_sq = float(stats["y_sq_sum"].sum())
                total_sst = total_y_sq - total_y**2 / total_n
                tuned_sse = float(stats["sse_optuna"].sum())
                comparator_sse = float(stats[f"sse_{comparator}"].sum())
                if metric == "rmse":
                    exact_difference = math.sqrt(tuned_sse / total_n) - math.sqrt(
                        comparator_sse / total_n
                    )
                else:
                    exact_difference = (1.0 - tuned_sse / total_sst) - (
                        1.0 - comparator_sse / total_sst
                    )
                difference_rows.append(
                    {
                        "context": context,
                        "target": target,
                        "comparison": f"optuna_minus_{comparator}",
                        "metric": metric,
                        "point_difference": float(exact_difference),
                        "ci_low": float(np.quantile(values, 0.025)),
                        "ci_high": float(np.quantile(values, 0.975)),
                        "iterations": iterations,
                    }
                )
    return pd.DataFrame(absolute_rows), pd.DataFrame(difference_rows)


def recommendation_bootstrap(
    frames: dict[str, pd.DataFrame], iterations: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = frames["fixed"].geometry_key.to_numpy()
    aligned = {
        model: frame.set_index("geometry_key").loc[keys]
        for model, frame in frames.items()
    }
    rng = np.random.default_rng(seed)
    metrics = ("top_1_hit", "near_optimal_top_1_hit", "min_quality_regret")
    rows: list[dict[str, object]] = []
    difference_rows: list[dict[str, object]] = []
    sample_indices = rng.integers(
        0, len(keys), size=(iterations, len(keys)), endpoint=False
    )
    for metric in metrics:
        values_by_model = {
            model: frame[metric].to_numpy(dtype=float)
            for model, frame in aligned.items()
        }
        samples_by_model = {
            model: values[sample_indices].mean(axis=1)
            for model, values in values_by_model.items()
        }
        for model, values in values_by_model.items():
            samples = samples_by_model[model]
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "point_estimate": float(values.mean()),
                    "ci_low": float(np.quantile(samples, 0.025)),
                    "ci_high": float(np.quantile(samples, 0.975)),
                    "iterations": iterations,
                }
            )
        for comparator in ("fixed_cv_rounds", "fixed"):
            differences = (
                samples_by_model["optuna"] - samples_by_model[comparator]
            )
            difference_rows.append(
                {
                    "comparison": f"optuna_minus_{comparator}",
                    "metric": metric,
                    "point_difference": float(
                        values_by_model["optuna"].mean()
                        - values_by_model[comparator].mean()
                    ),
                    "ci_low": float(np.quantile(differences, 0.025)),
                    "ci_high": float(np.quantile(differences, 0.975)),
                    "iterations": iterations,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(difference_rows)


def plot_primary_metrics(
    pooled: pd.DataFrame,
    intervals: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25))
    x = np.arange(len(TARGETS))
    offsets = {"fixed": -0.22, "fixed_cv_rounds": 0.0, "optuna": 0.22}

    for ax, metric in zip(axes, ("rmse", "r2"), strict=True):
        for model in MODELS:
            points = []
            lower = []
            upper = []
            for target in TARGETS:
                point = float(
                    pooled.loc[
                        pooled.model.eq(model) & pooled.target.eq(target), metric
                    ].iloc[0]
                )
                ci = intervals.loc[
                    intervals.model.eq(model)
                    & intervals.target.eq(target)
                    & intervals.metric.eq(metric)
                ].iloc[0]
                points.append(point)
                lower.append(point - float(ci.ci_low))
                upper.append(float(ci.ci_high) - point)
            ax.errorbar(
                x + offsets[model],
                points,
                yerr=np.vstack([lower, upper]),
                fmt=MODEL_MARKERS[model],
                markersize=7,
                capsize=3,
                linewidth=1.35,
                color=MODEL_COLOURS[model],
                label=MODEL_LABELS[model],
            )
            for xx, point in zip(x + offsets[model], points, strict=True):
                ax.annotate(
                    f"{point:.3f}",
                    (xx, point),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.set_xticks(x, [TARGET_LABELS[target] for target in TARGETS])
        ax.set_ylabel("RMSE (lower is better)" if metric == "rmse" else "$R^2$ (higher is better)")
        ax.set_title("Nested OOF RMSE" if metric == "rmse" else "Nested OOF $R^2$")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3)
    fig.suptitle(
        "Primary internal evidence: ten-fold nested grouped out-of-fold evaluation",
        y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save_figure(fig, output_dir, "optuna_fair_nested_oof_metrics")


def plot_fold_stability(folds: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.15), sharex=True)
    for ax, target in zip(axes, TARGETS, strict=True):
        target_data = folds.loc[folds.target.eq(target)]
        for model in MODELS:
            frame = target_data.loc[target_data.model.eq(model)].sort_values("outer_fold")
            ax.plot(
                frame.outer_fold,
                frame.rmse,
                marker=MODEL_MARKERS[model],
                markersize=4.5,
                linewidth=1.25,
                color=MODEL_COLOURS[model],
                label=MODEL_LABELS[model],
            )
        ax.set_xticks(sorted(target_data.outer_fold.unique()))
        ax.set_xlabel("Outer geometry fold")
        ax.set_ylabel("RMSE (lower is better)")
        ax.set_title(TARGET_LABELS[target])
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Performance variation across ten held-out STEP-file cohorts", y=1.02)
    fig.tight_layout()
    save_figure(fig, output_dir, "optuna_fair_outer_fold_stability")


def plot_paired_differences(differences: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.25), sharex=False)
    contexts = (
        ("nested_oof", "Primary internal: nested grouped OOF"),
        ("holdout_sensitivity", "Consumed holdout: sensitivity only"),
    )
    comparison_specs = (
        (
            "optuna_minus_fixed_cv_rounds",
            "vs Fixed + CV rounds",
            MODEL_COLOURS["fixed_cv_rounds"],
            "D",
        ),
        ("optuna_minus_fixed", "vs Fixed 600 (legacy)", MODEL_COLOURS["fixed"], "s"),
        ("optuna_minus_fixed_600", "vs Fixed 600 (legacy)", MODEL_COLOURS["fixed"], "s"),
    )
    y_positions = {
        ("min_quality", "primary"): 3,
        ("min_quality", "legacy"): 2,
        ("avg_quality", "primary"): 1,
        ("avg_quality", "legacy"): 0,
    }
    y_labels = [
        "Average · legacy",
        "Average · primary",
        "Minimum · legacy",
        "Minimum · primary",
    ]

    for ax, (context, title) in zip(axes, contexts, strict=True):
        part = differences.loc[
            differences.context.eq(context) & differences.metric.eq("rmse")
        ]
        for comparison, label, colour, marker in comparison_specs:
            selected = part.loc[part.comparison.eq(comparison)]
            if selected.empty:
                continue
            kind = "primary" if "fixed_cv_rounds" in comparison else "legacy"
            for _, row in selected.iterrows():
                yy = y_positions[(str(row.target), kind)]
                point = float(row.point_difference)
                ax.errorbar(
                    point,
                    yy,
                    xerr=np.array(
                        [[point - float(row.ci_low)], [float(row.ci_high) - point]]
                    ),
                    fmt=marker,
                    color=colour,
                    capsize=3,
                    markersize=6,
                    linewidth=1.35,
                    label=label if yy == (3 if kind == "primary" else 2) else None,
                )
                ax.annotate(
                    f"{point:+.4f}",
                    (point, yy),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
        ax.axvline(0, color="0.25", linewidth=1.0)
        ax.set_yticks(range(4), y_labels)
        ax.set_xlabel("RMSE difference (negative favours Optuna)")
        ax.set_title(title)
    fig.suptitle("Paired geometry-bootstrap differences with 95% intervals", y=1.02)
    fig.tight_layout()
    save_figure(fig, output_dir, "optuna_fair_paired_rmse_differences")


def plot_recommendations(
    frames: dict[str, pd.DataFrame],
    differences: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))
    metrics = ("top_1_hit", "near_optimal_top_1_hit", "top_3_hit", "near_optimal_top_3_hit")
    labels = ("Top-1", "Near Top-1", "Top-3", "Near Top-3")
    x = np.arange(len(metrics))
    width = 0.24
    for offset, model in enumerate(MODELS):
        values = 100 * frames[model].loc[:, metrics].mean().to_numpy(dtype=float)
        bars = axes[0].bar(
            x + (offset - 1) * width,
            values,
            width,
            color=MODEL_COLOURS[model],
            label=MODEL_LABELS[model],
            alpha=0.9,
        )
        axes[0].bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
    axes[0].set_xticks(x, labels, rotation=15, ha="right")
    axes[0].set_ylabel("Rate across 500 complete geometries (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Nested OOF recommendation hit rates")
    axes[0].legend(frameon=False, loc="upper left")

    display_metrics = (
        ("top_1_hit", "Top-1", 1),
        ("near_optimal_top_1_hit", "Near Top-1", 0),
    )
    comparison_specs = (
        (
            "optuna_minus_fixed_cv_rounds",
            "vs Fixed + CV rounds",
            MODEL_COLOURS["fixed_cv_rounds"],
            "D",
            0.12,
        ),
        (
            "optuna_minus_fixed",
            "vs Fixed 600 (legacy)",
            MODEL_COLOURS["fixed"],
            "s",
            -0.12,
        ),
    )
    for metric, _, base_y in display_metrics:
        for comparison, label, colour, marker, offset in comparison_specs:
            row = differences.loc[
                differences.metric.eq(metric)
                & differences.comparison.eq(comparison)
            ].iloc[0]
            point = 100.0 * float(row.point_difference)
            low = 100.0 * float(row.ci_low)
            high = 100.0 * float(row.ci_high)
            axes[1].errorbar(
                point,
                base_y + offset,
                xerr=np.array([[point - low], [high - point]]),
                fmt=marker,
                color=colour,
                capsize=3,
                markersize=6,
                linewidth=1.35,
                label=label if metric == "top_1_hit" else None,
            )
    axes[1].axvline(0, color="0.25", linewidth=1.0)
    axes[1].set_yticks(
        [base_y for _, _, base_y in display_metrics],
        [label for _, label, _ in display_metrics],
    )
    axes[1].set_xlabel("Hit-rate difference (percentage points)")
    axes[1].set_title("Paired hit-rate differences")
    axes[1].text(
        0.02,
        0.50,
        "Green diamond: vs primary\nOrange square: vs legacy",
        transform=axes[1].transAxes,
        fontsize=8,
        color="0.35",
        ha="left",
        va="center",
    )

    for comparison, label, colour, marker, offset in comparison_specs:
        row = differences.loc[
            differences.metric.eq("min_quality_regret")
            & differences.comparison.eq(comparison)
        ].iloc[0]
        point = float(row.point_difference)
        low = float(row.ci_low)
        high = float(row.ci_high)
        axes[2].errorbar(
            point,
            offset,
            xerr=np.array([[point - low], [high - point]]),
            fmt=marker,
            color=colour,
            capsize=3,
            markersize=6,
            linewidth=1.35,
            label=label,
        )
        axes[2].annotate(
            f"{point:+.4f}",
            (point, offset),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[2].axvline(0, color="0.25", linewidth=1.0)
    axes[2].set_yticks([])
    axes[2].set_ylim(-0.45, 0.45)
    axes[2].xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[2].set_xlabel("Regret difference (absolute quality)")
    axes[2].set_title("Paired regret differences")
    axes[2].text(
        0.02,
        0.03,
        "Negative values favour Optuna",
        transform=axes[2].transAxes,
        fontsize=8,
        color="0.35",
        ha="left",
        va="bottom",
    )
    fig.suptitle(
        "Primary internal evidence from held-out STEP-file predictions",
        y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, output_dir, "optuna_fair_nested_oof_recommendation")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=5_000)
    args = parser.parse_args()

    configure_style()
    audit = validate_primary_run()
    prediction = pd.read_csv(DERIVED / "optuna_nested_oof_predictions.csv")
    pooled = pd.read_csv(DERIVED / "optuna_regression_metrics_pooled.csv")
    folds = pd.read_csv(DERIVED / "optuna_regression_metrics_by_fold.csv")
    validate_primary_outputs(prediction, pooled, folds, audit)
    holdout_prediction = pd.read_csv(MAX_DIR / "derived" / "holdout_predictions.csv")

    nested_absolute, nested_differences = bootstrap_predictions(
        prediction,
        "nested_oof",
        MODELS,
        args.bootstrap,
        seed=42,
    )
    holdout_absolute, holdout_differences = bootstrap_predictions(
        holdout_prediction,
        "holdout_sensitivity",
        ("fixed_600", "fixed_cv_rounds", "optuna"),
        args.bootstrap,
        seed=420,
    )
    absolute = pd.concat([nested_absolute, holdout_absolute], ignore_index=True)
    differences = pd.concat([nested_differences, holdout_differences], ignore_index=True)
    absolute.to_csv(DERIVED / "optuna_fair_absolute_bootstrap.csv", index=False)
    differences.to_csv(DERIVED / "optuna_fair_paired_differences.csv", index=False)

    recommendation_frames = {
        "fixed": pd.read_csv(DERIVED / "fixed_oof_recommendations.csv"),
        "fixed_cv_rounds": pd.read_csv(DERIVED / "fixed_cv_rounds_oof_recommendations.csv"),
        "optuna": pd.read_csv(DERIVED / "optuna_oof_recommendations.csv"),
    }
    recommendation_intervals, recommendation_differences = recommendation_bootstrap(
        recommendation_frames, args.bootstrap, seed=4242
    )
    recommendation_intervals.to_csv(
        DERIVED / "optuna_fair_recommendation_bootstrap.csv", index=False
    )
    recommendation_differences.to_csv(
        DERIVED / "optuna_fair_recommendation_differences.csv", index=False
    )

    plot_primary_metrics(
        pooled,
        nested_absolute,
        args.output_dir,
    )
    plot_fold_stability(folds, args.output_dir)
    plot_paired_differences(differences, args.output_dir)
    plot_recommendations(
        recommendation_frames,
        recommendation_differences,
        args.output_dir,
    )
    print(f"Wrote fair Optuna comparison figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
