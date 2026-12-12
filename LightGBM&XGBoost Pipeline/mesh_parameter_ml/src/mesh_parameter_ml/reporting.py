"""Report generation for mesh_parameter_ml."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import configured_path, resolve_path
from .io_utils import read_dataframe, write_dataframe
from .plotting import generate_plots

LOGGER = logging.getLogger(__name__)


def generate_report(reports_dir: str | Path, models_dir: str | Path, config: dict[str, Any]) -> Path:
    """Generate feature importance tables, plots and summary.md."""
    reports = resolve_path(config, reports_dir)
    models = resolve_path(config, models_dir)
    reports.mkdir(parents=True, exist_ok=True)
    _export_feature_importances(models, reports)
    generate_plots(reports, config)
    summary_path = reports / "summary.md"
    summary_path.write_text(_summary_markdown(reports), encoding="utf-8")
    LOGGER.info("Summary geschrieben: %s", summary_path)
    return summary_path


def _export_feature_importances(models: Path, reports: Path) -> None:
    gate_path = models / "standard_gate.joblib"
    if gate_path.exists():
        artifact = joblib.load(gate_path)
        model = artifact["model"].named_steps["model"]
        df = pd.DataFrame({"feature": artifact["features"], "importance": model.feature_importances_})
        write_dataframe(df.sort_values("importance", ascending=False), reports / "feature_importance_gate.csv")
    elif not (reports / "feature_importance_gate.csv").exists():
        write_dataframe(pd.DataFrame(columns=["feature", "importance"]), reports / "feature_importance_gate.csv")

    ranker_path = models / "ranker.joblib"
    if ranker_path.exists():
        artifact = joblib.load(ranker_path)
        features = list(artifact["preprocessor"].get_feature_names_out())
        importances = artifact["model"].feature_importances_
        df = pd.DataFrame({"feature": features, "importance": importances})
        write_dataframe(df.sort_values("importance", ascending=False), reports / "feature_importance_ranker.csv")
    elif not (reports / "feature_importance_ranker.csv").exists():
        write_dataframe(pd.DataFrame(columns=["feature", "importance"]), reports / "feature_importance_ranker.csv")

    aux_rows = []
    for path in models.glob("*_model.joblib"):
        if path.name in {"standard_gate.joblib", "ranker.joblib"}:
            continue
        try:
            artifact = joblib.load(path)
            model = artifact["model"]
            if not hasattr(model, "feature_importances_"):
                continue
            features = list(artifact["preprocessor"].get_feature_names_out())
            for feature, importance in zip(features, model.feature_importances_, strict=False):
                aux_rows.append({"model": path.stem, "feature": feature, "importance": importance})
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Feature Importance für %s nicht verfügbar: %s", path.name, exc)
    if aux_rows:
        write_dataframe(pd.DataFrame(aux_rows).sort_values(["model", "importance"], ascending=[True, False]), reports / "feature_importance_auxiliary.csv")
    elif not (reports / "feature_importance_auxiliary.csv").exists():
        write_dataframe(pd.DataFrame(columns=["model", "feature", "importance"]), reports / "feature_importance_auxiliary.csv")


def _summary_markdown(reports: Path) -> str:
    evaluation = _read_optional(reports / "policy_evaluation.csv")
    by_cluster = _read_optional(reports / "policy_evaluation_by_cluster.csv")
    gate_importance = _read_optional(reports / "feature_importance_gate.csv")
    ranker_importance = _read_optional(reports / "feature_importance_ranker.csv")

    if evaluation.empty:
        return "# Mesh-Parameter-ML Summary\n\nEs liegt noch keine Policy-Evaluation vor.\n"

    row = evaluation.iloc[0]
    problematic = by_cluster.sort_values("mean_policy_regret_vs_full_sweep", ascending=False).head(5) if not by_cluster.empty else pd.DataFrame()
    gate_top = ", ".join(gate_importance.head(5)["feature"].astype(str)) if not gate_importance.empty else "noch nicht verfügbar"
    ranker_top = ", ".join(ranker_importance.head(5)["feature"].astype(str)) if not ranker_importance.empty else "noch nicht verfügbar"

    lines = [
        "# Mesh-Parameter-ML Summary",
        "",
        "## Überblick",
        "",
        f"- Verarbeitete Dateien in der Evaluation: {_fmt_int(row.get('files'))}",
        f"- Standard war gut genug in {_fmt_pct(row.get('share_standard_is_good_enough'))} der Fälle.",
        f"- Die Policy spart im Mittel {_fmt_pct(row.get('runs_saved_ratio'))} der Gmsh-Läufe.",
        f"- Mittlerer Policy-Regret gegenüber Full Sweep: {_fmt_float(row.get('mean_policy_regret_vs_full_sweep'))}",
        f"- Median Policy-Regret gegenüber Full Sweep: {_fmt_float(row.get('median_policy_regret_vs_full_sweep'))}",
        f"- Verpasste Verbesserungschancen: {_fmt_pct(row.get('missed_opportunity_rate'))}",
        f"- Unnötige Abweichungen vom Standard: {_fmt_pct(row.get('false_deviation_rate'))}",
        "",
        "## Interpretation",
        "",
        "Der Full Sweep ist die Referenz: Er kennt alle beobachteten Kandidaten pro Datei. "
        "Die Policy wird daran gemessen, welchen besten tatsächlich beobachteten Score sie mit ihrem kleineren Kandidatenset erreicht hätte.",
        "",
        "Policy-Regret ist die Differenz zwischen bestem Full-Sweep-Score und bestem Score innerhalb der empfohlenen Kandidaten. "
        "Runs saved misst den Anteil nicht ausgeführter Kandidaten gegenüber dem vollständigen Sweep.",
        "",
        "## Problematische Cluster",
        "",
    ]
    if problematic.empty:
        lines.append("Noch keine Cluster-Auswertung verfügbar.")
    else:
        for _, cluster in problematic.iterrows():
            lines.append(
                f"- Cluster {cluster.get('geometry_cluster')}: "
                f"Mean Regret {_fmt_float(cluster.get('mean_policy_regret_vs_full_sweep'))}, "
                f"Missed Opportunities {_fmt_pct(cluster.get('missed_opportunity_rate'))}, "
                f"False Deviations {_fmt_pct(cluster.get('false_deviation_rate'))}"
            )
    lines.extend(
        [
            "",
            "## Wichtige Features",
            "",
            f"- Standard-Gate: {gate_top}",
            f"- Ranker: {ranker_top}",
            "",
            "## Nächste Kontrollen",
            "",
            "Prüfe `bad_cases.csv`, wenn der mittlere Regret niedrig wirkt, aber einzelne Dateien hohe Verluste zeigen. "
            "Bei vielen Missed Opportunities sollte die Gate-Kostenfunktion stärker gegen verpasste Verbesserungen gewichtet oder `threshold_high` gesenkt werden.",
        ]
    )
    return "\n".join(lines) + "\n"


def _read_optional(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return read_dataframe(path)


def _fmt_pct(value: Any) -> str:
    try:
        if pd.isna(value):
            return "n/a"
        return f"{100 * float(value):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_float(value: Any) -> str:
    try:
        if pd.isna(value):
            return "n/a"
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_int(value: Any) -> str:
    try:
        if pd.isna(value):
            return "n/a"
        return str(int(value))
    except (TypeError, ValueError):
        return "n/a"


def generate_report_from_config(config: dict[str, Any]) -> Path:
    """Generate report using configured paths."""
    return generate_report(configured_path(config, "reports_dir"), configured_path(config, "models_dir"), config)
