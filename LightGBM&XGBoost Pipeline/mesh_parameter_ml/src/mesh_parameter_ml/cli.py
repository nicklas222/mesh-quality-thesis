"""Command line interface for mesh_parameter_ml."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Callable

from .archive_utils import prepare_step_source
from .clustering import cluster_geometries
from .config import configured_path, ensure_configured_dirs, load_config
from .dataset import build_ml_dataset
from .drq_dataset import build_drq_training_dataset
from .evaluation import evaluate_policy
from .geometry_features import extract_features
from .gmsh_sweep import build_sweep_plan, run_sweep
from .io_utils import setup_logging
from .mesh_analysis import analyze_meshes
from .models.auxiliary import train_auxiliary_models
from .models.ranker import train_ranker
from .models.standard_gate import train_standard_gate
from .reporting import generate_report
from .scoring import score_runs

LOGGER = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0
    try:
        config = load_config(args.config)
        setup_logging(config.get("logging", {}).get("level", "INFO"))
        ensure_configured_dirs(config)
        args.handler(args, config)
        return 0
    except Exception as exc:  # noqa: BLE001
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        LOGGER.error("CLI-Befehl fehlgeschlagen: %s", exc)
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    """Build argparse parser."""
    parser = argparse.ArgumentParser(prog="meshml", description="ML-Pipeline für Gmsh-Parameterempfehlungen")
    sub = parser.add_subparsers(dest="command")
    _add_prepare_step_files(sub)
    _add_extract(sub)
    _add_cluster(sub)
    _add_build_sweep(sub)
    _add_run_sweep(sub)
    _add_analyze_meshes(sub)
    _add_score_runs(sub)
    _add_build_dataset(sub)
    _add_build_drq_dataset(sub)
    _add_train_gate(sub)
    _add_train_ranker(sub)
    _add_train_auxiliary(sub)
    _add_evaluate_policy(sub)
    _add_report(sub)
    _add_run_all(sub)
    return parser


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/default.yaml", help="Pfad zur YAML-Konfiguration")


def _set_handler(parser: argparse.ArgumentParser, handler: Callable[[argparse.Namespace, dict[str, Any]], Any]) -> None:
    _add_config(parser)
    parser.set_defaults(handler=handler)


def _add_prepare_step_files(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("prepare-step-files", help="STEP-Dateien oder Archive vorbereiten")
    parser.add_argument("--step-dir", required=True, help="Ordner, STEP-Datei oder Archiv")
    parser.add_argument("--max-step-files", type=int, default=None, help="Nur die ersten N STEP-Dateien vorbereiten")
    parser.add_argument("--force", action="store_true")
    _set_handler(parser, _cmd_prepare_step_files)


def _cmd_prepare_step_files(args: argparse.Namespace, config: dict[str, Any]) -> None:
    files, roots = prepare_step_source(
        Path(args.step_dir),
        configured_path(config, "raw_dir") / "extracted_step_archives",
        force_extract=args.force,
        max_files=args.max_step_files,
    )
    root_text = ", ".join(str(root) for root in roots) if roots else "direkt aus Quelle"
    print(f"STEP-Dateien vorbereitet: {len(files)} Dateien ({root_text})")


def _add_extract(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("extract-features", help="STEP-Geometriefeatures extrahieren")
    parser.add_argument("--step-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-step-files", type=int, default=None, help="Nur die ersten N STEP-Dateien verarbeiten")
    _set_handler(parser, _cmd_extract)


def _cmd_extract(args: argparse.Namespace, config: dict[str, Any]) -> None:
    step_dir = args.step_dir or configured_path(config, "step_dir")
    out = args.out or configured_path(config, "processed_dir")
    df = extract_features(step_dir, out, config, force=args.force, max_files=args.max_step_files)
    print(f"Geometriefeatures: {len(df)} Zeilen")


def _add_cluster(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("cluster-geometries", help="Geometrien clustern")
    parser.add_argument("--features", default=None)
    parser.add_argument("--out", default=None)
    _set_handler(parser, _cmd_cluster)


def _cmd_cluster(args: argparse.Namespace, config: dict[str, Any]) -> None:
    features = args.features or configured_path(config, "processed_dir") / "geometry_features.parquet"
    out = args.out or configured_path(config, "processed_dir")
    df = cluster_geometries(features, out, config)
    print(f"Geometriecluster: {len(df)} Dateien")


def _add_build_sweep(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("build-sweep", help="Gmsh-Sweep-Plan erstellen")
    parser.add_argument("--features", default=None)
    parser.add_argument("--out", default=None)
    _set_handler(parser, _cmd_build_sweep)


def _cmd_build_sweep(args: argparse.Namespace, config: dict[str, Any]) -> None:
    features = args.features or configured_path(config, "processed_dir") / "geometry_features.parquet"
    out = args.out or configured_path(config, "processed_dir") / "sweep_plan.parquet"
    df = build_sweep_plan(features, out, config)
    print(f"Sweep-Plan: {len(df)} Läufe")


def _add_run_sweep(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("run-sweep", help="Gmsh-Sweep ausführen")
    parser.add_argument("--sweep", default=None)
    parser.add_argument("--step-dir", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true")
    _set_handler(parser, _cmd_run_sweep)


def _cmd_run_sweep(args: argparse.Namespace, config: dict[str, Any]) -> None:
    sweep = args.sweep or configured_path(config, "processed_dir") / "sweep_plan.parquet"
    step_dir = args.step_dir or configured_path(config, "step_dir")
    out = args.out or configured_path(config, "processed_dir")
    df = run_sweep(sweep, step_dir, out, config, force=args.force)
    print(f"Gmsh-Läufe protokolliert: {len(df)}")


def _add_analyze_meshes(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("analyze-meshes", help="Mesh-Dateien analysieren")
    parser.add_argument("--runs", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--force", action="store_true")
    _set_handler(parser, _cmd_analyze_meshes)


def _cmd_analyze_meshes(args: argparse.Namespace, config: dict[str, Any]) -> None:
    runs = args.runs or configured_path(config, "processed_dir") / "gmsh_runs.parquet"
    out = args.out or configured_path(config, "processed_dir")
    df = analyze_meshes(runs, out, config, force=args.force)
    print(f"Mesh-Features: {len(df)} Zeilen")


def _add_score_runs(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("score-runs", help="Mesh-Läufe bewerten")
    parser.add_argument("--mesh-features", default=None)
    parser.add_argument("--out", default=None)
    _set_handler(parser, _cmd_score_runs)


def _cmd_score_runs(args: argparse.Namespace, config: dict[str, Any]) -> None:
    mesh_features = args.mesh_features or configured_path(config, "processed_dir") / "mesh_features.parquet"
    out = args.out or configured_path(config, "processed_dir")
    df = score_runs(mesh_features, out, config)
    print(f"Scored Runs: {len(df)}")


def _add_build_dataset(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("build-dataset", help="ML-Dataset erzeugen")
    parser.add_argument("--scored-runs", default=None)
    parser.add_argument("--geometry-features", default=None)
    parser.add_argument("--geometry-clusters", default=None)
    parser.add_argument("--out", default=None)
    _set_handler(parser, _cmd_build_dataset)


def _cmd_build_dataset(args: argparse.Namespace, config: dict[str, Any]) -> None:
    scored = args.scored_runs or configured_path(config, "processed_dir") / "scored_runs.parquet"
    geometry = args.geometry_features or configured_path(config, "processed_dir") / "geometry_features.parquet"
    out = args.out or configured_path(config, "processed_dir")
    df = build_ml_dataset(scored, geometry, out, config, geometry_clusters_path=args.geometry_clusters)
    print(f"ML-Dataset: {len(df)} Zeilen")


def _add_build_drq_dataset(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("build-drq-dataset", help="Dr.Q-Ergebnisse mit Geometriefeatures mergen")
    parser.add_argument("--drq-results", required=True, help="Pfad zu Dr.Q mesh_quality_summary.csv")
    parser.add_argument("--geometry-features", default=None)
    parser.add_argument("--geometry-clusters", default=None)
    parser.add_argument("--out", default=None)
    _set_handler(parser, _cmd_build_drq_dataset)


def _cmd_build_drq_dataset(args: argparse.Namespace, config: dict[str, Any]) -> None:
    geometry = args.geometry_features or configured_path(config, "processed_dir") / "geometry_features.parquet"
    out = args.out or configured_path(config, "processed_dir")
    df = build_drq_training_dataset(
        args.drq_results,
        geometry,
        out,
        config,
        geometry_clusters_path=args.geometry_clusters,
    )
    print(f"Dr.Q LightGBM-Dataset: {len(df)} Zeilen")


def _add_train_gate(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("train-gate", help="Standard-Gate trainieren")
    parser.add_argument("--dataset", default=None)
    _set_handler(parser, _cmd_train_gate)


def _cmd_train_gate(args: argparse.Namespace, config: dict[str, Any]) -> None:
    dataset = args.dataset or configured_path(config, "processed_dir") / "ml_dataset.parquet"
    train_standard_gate(dataset, configured_path(config, "models_dir"), configured_path(config, "reports_dir"), config)
    print("Standard-Gate trainiert")


def _add_train_ranker(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("train-ranker", help="Ranker trainieren")
    parser.add_argument("--dataset", default=None)
    _set_handler(parser, _cmd_train_ranker)


def _cmd_train_ranker(args: argparse.Namespace, config: dict[str, Any]) -> None:
    dataset = args.dataset or configured_path(config, "processed_dir") / "ml_dataset.parquet"
    train_ranker(dataset, configured_path(config, "models_dir"), configured_path(config, "reports_dir"), config)
    print("Ranker trainiert")


def _add_train_auxiliary(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("train-auxiliary", help="Zusatzmodelle trainieren")
    parser.add_argument("--dataset", default=None)
    _set_handler(parser, _cmd_train_auxiliary)


def _cmd_train_auxiliary(args: argparse.Namespace, config: dict[str, Any]) -> None:
    dataset = args.dataset or configured_path(config, "processed_dir") / "ml_dataset.parquet"
    train_auxiliary_models(dataset, configured_path(config, "models_dir"), configured_path(config, "reports_dir"), config)
    print("Zusatzmodelle verarbeitet")


def _add_evaluate_policy(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("evaluate-policy", help="Policy offline evaluieren")
    parser.add_argument("--dataset", default=None)
    _set_handler(parser, _cmd_evaluate_policy)


def _cmd_evaluate_policy(args: argparse.Namespace, config: dict[str, Any]) -> None:
    dataset = args.dataset or configured_path(config, "processed_dir") / "ml_dataset.parquet"
    result = evaluate_policy(dataset, configured_path(config, "models_dir"), configured_path(config, "reports_dir"), config)
    print(f"Policy-Evaluation: {int(result['summary'].iloc[0]['files'])} Dateien")


def _add_report(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("report", help="Reports und Plots erzeugen")
    _set_handler(parser, _cmd_report)


def _cmd_report(args: argparse.Namespace, config: dict[str, Any]) -> None:
    path = generate_report(configured_path(config, "reports_dir"), configured_path(config, "models_dir"), config)
    print(f"Report geschrieben: {path}")


def _add_run_all(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = sub.add_parser("run-all", help="Vollständige Pipeline ausführen")
    parser.add_argument("--step-dir", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-step-files", type=int, default=None, help="Nur die ersten N STEP-Dateien verarbeiten")
    _set_handler(parser, _cmd_run_all)


def _cmd_run_all(args: argparse.Namespace, config: dict[str, Any]) -> None:
    step_dir = Path(args.step_dir) if args.step_dir else configured_path(config, "step_dir")
    processed = configured_path(config, "processed_dir")
    models = configured_path(config, "models_dir")
    reports = configured_path(config, "reports_dir")
    scored_path = processed / "scored_runs.parquet"

    features = extract_features(step_dir, processed, config, force=args.force, max_files=args.max_step_files)
    cluster_geometries(processed / "geometry_features.parquet", processed, config)
    build_sweep_plan(processed / "geometry_features.parquet", processed / "sweep_plan.parquet", config)
    if importlib.util.find_spec("gmsh") is None and scored_path.exists() and not args.force:
        LOGGER.warning("Gmsh ist nicht verfügbar; vorhandene scored_runs werden weiterverwendet: %s", scored_path)
    else:
        runs = run_sweep(processed / "sweep_plan.parquet", step_dir, processed, config, force=args.force)
        import_failed = "status" in runs.columns and runs["status"].astype(str).eq("gmsh_import_failed").all()
        if import_failed and scored_path.exists() and not args.force:
            LOGGER.warning("Gmsh-Import fehlgeschlagen; vorhandene scored_runs werden weiterverwendet: %s", scored_path)
        else:
            analyze_meshes(processed / "gmsh_runs.parquet", processed, config, force=args.force)
            score_runs(processed / "mesh_features.parquet", processed, config)
    build_ml_dataset(scored_path, processed / "geometry_features.parquet", processed, config)
    train_standard_gate(processed / "ml_dataset.parquet", models, reports, config)
    train_ranker(processed / "ml_dataset.parquet", models, reports, config)
    train_auxiliary_models(processed / "ml_dataset.parquet", models, reports, config)
    evaluate_policy(processed / "ml_dataset.parquet", models, reports, config)
    generate_report(reports, models, config)
    print(f"run-all abgeschlossen: {len(features)} STEP-Dateien verarbeitet")


if __name__ == "__main__":
    raise SystemExit(main())
