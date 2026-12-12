"""Gmsh candidate generation and optional sweep execution."""

from __future__ import annotations

import itertools
import logging
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import configured_path, resolve_path
from .io_utils import read_dataframe, stable_json_hash, write_dataframe

LOGGER = logging.getLogger(__name__)

PARAMETER_COLUMNS = [
    "keepWireEdges",
    "smallFeatureToleranceRelative",
    "detectionMode",
    "meshSizeMinFactor",
    "meshSizeMaxFactor",
    "curvaturePoints",
    "optimize",
]


def standard_candidate(config: dict[str, Any]) -> dict[str, Any]:
    """Return the configured standard Gmsh candidate."""
    candidate = dict(config.get("sweep", {}).get("standard_candidate", {}))
    fallback = {
        "keepWireEdges": False,
        "smallFeatureToleranceRelative": 0.0,
        "detectionMode": "standard",
        "meshSizeMinFactor": 0.03,
        "meshSizeMaxFactor": 2.5,
        "curvaturePoints": 0,
        "optimize": True,
    }
    fallback.update(candidate)
    return {key: fallback[key] for key in PARAMETER_COLUMNS}


def candidate_id(parameters: dict[str, Any]) -> str:
    """Stable ID based only on parameter values."""
    payload = {key: _normalize_value(parameters.get(key)) for key in PARAMETER_COLUMNS}
    return stable_json_hash(payload, prefix="cand_", length=12)


def run_id(file_name: str, cand_id: str) -> str:
    """Stable run ID for one file and one candidate."""
    return stable_json_hash({"file": file_name, "candidate_id": cand_id}, prefix="run_", length=16)


def is_standard_parameters(parameters: dict[str, Any], config: dict[str, Any]) -> bool:
    """Return True when parameters match the standard candidate."""
    std = standard_candidate(config)
    return all(_normalize_value(parameters.get(key)) == _normalize_value(std.get(key)) for key in PARAMETER_COLUMNS)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return round(float(value), 12)
    return value


def _safe_float(row: pd.Series, column: str, default: float = np.nan) -> float:
    try:
        value = row.get(column, default)
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _values(config: dict[str, Any], key: str) -> list[Any]:
    return list(config.get("sweep", {}).get("parameters", {}).get(key, [standard_candidate(config)[key]]))


def build_candidate_grid(geometry_row: pd.Series | dict[str, Any], config: dict[str, Any]) -> list[dict[str, Any]]:
    """Build a bounded, geometry-aware candidate list for one geometry."""
    row = pd.Series(geometry_row)
    std = standard_candidate(config)
    small_ratio = _safe_float(row, "small_feature_ratio_to_bbox")
    curved_ratio = _safe_float(row, "curved_entity_ratio", 0.0)
    curved_count = _safe_float(row, "curved_entity_count", 0.0)
    circle_count = _safe_float(row, "circle_radius_count", 0.0)
    cylinder_count = _safe_float(row, "cylinder_radius_count", 0.0)
    bbox_aspect = _safe_float(row, "bbox_aspect_ratio", 1.0)
    topology = _safe_float(row, "topology_complexity_score", 0.0)

    detection_modes = ["standard"]
    if (math.isfinite(curved_ratio) and curved_ratio > 0.05) or curved_count > 0:
        detection_modes.append("curvature")
    if circle_count > 0 or cylinder_count > 0:
        detection_modes.append("holes_cylinders")
    if (math.isfinite(small_ratio) and small_ratio < 0.03) or topology > 12:
        detection_modes.append("small_features")
    if not math.isfinite(small_ratio) and "small_features" in _values(config, "detectionMode"):
        detection_modes.append("small_features")
    detection_modes = _preserve_allowed(detection_modes, _values(config, "detectionMode"))

    tolerances = [0.0]
    allowed_tolerances = [float(v) for v in _values(config, "smallFeatureToleranceRelative")]
    if math.isfinite(small_ratio):
        if small_ratio < 0.005:
            tolerances.extend([0.025, 0.05, 0.10, 0.25, 0.50])
        elif small_ratio < 0.02:
            tolerances.extend([0.025, 0.05, 0.10, 0.25])
        else:
            tolerances.extend([0.025, 0.05])
    else:
        tolerances.extend([0.025, 0.05, 0.10])
    tolerances = _preserve_allowed(tolerances, allowed_tolerances)

    min_factors = [std["meshSizeMinFactor"]]
    if math.isfinite(small_ratio) and small_ratio < 0.02:
        min_factors.extend([0.03, 0.05])
    if topology > 10:
        min_factors.extend([0.05, 0.10])
    min_factors = _preserve_allowed(min_factors, _values(config, "meshSizeMinFactor"))

    max_factors = [std["meshSizeMaxFactor"]]
    if math.isfinite(bbox_aspect) and bbox_aspect > 20:
        max_factors.extend([1.5, 2.5])
    else:
        max_factors.extend([2.5, 4.0])
    max_factors = _preserve_allowed(max_factors, _values(config, "meshSizeMaxFactor"))

    keep_wire = [False]
    if topology > 9 or (math.isfinite(small_ratio) and small_ratio < 0.01):
        keep_wire.append(True)
    keep_wire = _preserve_allowed(keep_wire, _values(config, "keepWireEdges"))

    optimize_values = _preserve_allowed([True], _values(config, "optimize"))
    candidates: list[dict[str, Any]] = [std]
    max_candidates = int(config.get("sweep", {}).get("max_candidates_per_file", 120))

    for combo in itertools.product(keep_wire, tolerances, detection_modes, min_factors, max_factors, optimize_values):
        keep, tolerance, mode, min_factor, max_factor, optimize = combo
        curvature_points = [0]
        if mode == "curvature":
            curvature_points = _preserve_allowed([12, 20], _values(config, "curvaturePoints"))
        for points in curvature_points:
            candidate = {
                "keepWireEdges": bool(keep),
                "smallFeatureToleranceRelative": float(tolerance),
                "detectionMode": str(mode),
                "meshSizeMinFactor": float(min_factor),
                "meshSizeMaxFactor": float(max_factor),
                "curvaturePoints": int(points),
                "optimize": bool(optimize),
            }
            if candidate not in candidates:
                candidates.append(candidate)
            if len(candidates) >= max_candidates:
                return _with_candidate_ids(candidates[:max_candidates])
    return _with_candidate_ids(candidates)


def _preserve_allowed(values: list[Any], allowed: list[Any]) -> list[Any]:
    normalized_allowed = {_normalize_value(value): value for value in allowed}
    result = []
    seen = set()
    for value in values:
        key = _normalize_value(value)
        if key in normalized_allowed and key not in seen:
            result.append(normalized_allowed[key])
            seen.add(key)
    return result or [allowed[0]]


def _with_candidate_ids(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for candidate in candidates:
        row = {key: candidate[key] for key in PARAMETER_COLUMNS}
        row["candidate_id"] = candidate_id(row)
        if row["candidate_id"] in seen:
            continue
        seen.add(row["candidate_id"])
        result.append(row)
    return result


def build_sweep_plan(
    features_path: str | Path,
    out_path: str | Path,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build a sweep plan and export it."""
    features = read_dataframe(resolve_path(config, features_path))
    if features.empty:
        raise ValueError("geometry_features ist leer; Sweep-Plan kann nicht erzeugt werden.")

    rows: list[dict[str, Any]] = []
    max_runs = config.get("sweep", {}).get("max_runs")
    max_runs_per_file = config.get("sweep", {}).get("max_runs_per_file")
    for _, geometry in features.iterrows():
        candidates = build_candidate_grid(geometry, config)
        if max_runs_per_file is not None:
            candidates = candidates[: int(max_runs_per_file)]
        for candidate in candidates:
            row = {
                "run_id": run_id(str(geometry["file"]), candidate["candidate_id"]),
                "file": str(geometry["file"]),
                "file_path": str(geometry.get("file_path", "")),
                "candidate_id": candidate["candidate_id"],
                "is_standard_candidate": is_standard_parameters(candidate, config),
            }
            row.update({key: candidate[key] for key in PARAMETER_COLUMNS})
            rows.append(row)
            if max_runs is not None and len(rows) >= int(max_runs):
                break
        if max_runs is not None and len(rows) >= int(max_runs):
            break

    plan = pd.DataFrame(rows)
    out = resolve_path(config, out_path)
    write_dataframe(plan, out)
    if out.suffix.lower() == ".parquet":
        write_dataframe(plan, out.with_suffix(".csv"))
    return plan


def run_sweep(
    sweep_path: str | Path,
    step_dir: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Run Gmsh sweep rows. Import errors are stored as failed run rows."""
    sweep = read_dataframe(resolve_path(config, sweep_path))
    if sweep.empty:
        raise ValueError("Sweep-Plan ist leer.")
    out = resolve_path(config, out_dir)
    resolved_step_dir = resolve_path(config, step_dir)
    mesh_dir = resolve_path(config, config.get("paths", {}).get("mesh_dir", "data/processed/meshes"))
    mesh_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out / "gmsh_runs.parquet"

    existing = pd.DataFrame()
    done = set()
    if runs_path.exists() and not force and config.get("resume", {}).get("enabled", True):
        existing = read_dataframe(runs_path)
        if "run_id" in existing.columns:
            done = set(existing["run_id"].astype(str))

    try:
        import gmsh  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        LOGGER.error("Gmsh konnte nicht importiert werden: %s", exc)
        rows = [_gmsh_import_failure_row(row, exc) for _, row in sweep.iterrows() if str(row["run_id"]) not in done]
        result = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
        write_dataframe(result, runs_path)
        write_dataframe(result, runs_path.with_suffix(".csv"))
        return result

    pending_rows = []
    max_runs = config.get("sweep", {}).get("max_runs")
    max_runs_per_file = config.get("sweep", {}).get("max_runs_per_file")
    per_file_count: dict[str, int] = {}
    executed = 0
    for _, row in sweep.iterrows():
        rid = str(row["run_id"])
        file_name = str(row["file"])
        if rid in done:
            continue
        if max_runs is not None and executed >= int(max_runs):
            break
        if max_runs_per_file is not None and per_file_count.get(file_name, 0) >= int(max_runs_per_file):
            continue
        pending_rows.append(row.to_dict())
        executed += 1
        per_file_count[file_name] = per_file_count.get(file_name, 0) + 1

    n_jobs = max(1, int(config.get("parallel", {}).get("n_jobs", 1)))
    timeout_sec = config.get("sweep", {}).get("run_timeout_sec")
    timeout_sec = float(timeout_sec) if timeout_sec is not None else None
    if n_jobs == 1 and timeout_sec and timeout_sec > 0:
        rows = _run_sweep_with_timeout(pending_rows, mesh_dir, config, resolved_step_dir, timeout_sec)
    elif n_jobs == 1:
        rows = []
        for row_dict in pending_rows:
            row = pd.Series(row_dict)
            LOGGER.info("Starte Gmsh-Lauf: %s / %s", row.get("file"), row.get("candidate_id"))
            rows.append(_run_one_gmsh(row, gmsh, mesh_dir, config, resolved_step_dir))
    else:
        LOGGER.info("Starte %d Gmsh-Läufe parallel mit n_jobs=%d", len(pending_rows), n_jobs)
        rows = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_run_one_gmsh_worker)(row_dict, mesh_dir, config, resolved_step_dir) for row_dict in pending_rows
        )

    result = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    write_dataframe(result, runs_path)
    write_dataframe(result, runs_path.with_suffix(".csv"))
    return result


def _run_sweep_with_timeout(
    pending_rows: list[dict[str, Any]],
    mesh_dir: Path,
    config: dict[str, Any],
    resolved_step_dir: Path,
    timeout_sec: float,
) -> list[dict[str, Any]]:
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=1)
    rows: list[dict[str, Any]] = []
    try:
        for row_dict in pending_rows:
            row = pd.Series(row_dict)
            LOGGER.info("Starte Gmsh-Lauf: %s / %s", row.get("file"), row.get("candidate_id"))
            async_result = pool.apply_async(_run_one_gmsh_worker, (row_dict, mesh_dir, config, resolved_step_dir))
            try:
                rows.append(async_result.get(timeout=timeout_sec))
            except mp.TimeoutError:
                LOGGER.warning(
                    "Gmsh-Lauf Timeout nach %.1fs (%s): %s",
                    timeout_sec,
                    row.get("run_id"),
                    row.get("file"),
                )
                pool.terminate()
                pool.join()
                pool = ctx.Pool(processes=1)
                result = _run_row_base(row)
                result.update(
                    {
                        "gmsh_success": False,
                        "gmsh_error": f"Timeout after {timeout_sec:.1f}s",
                        "runtime_sec": timeout_sec,
                        "mesh_file": "",
                        "mesh_dimension": np.nan,
                        "status": "timeout",
                    }
                )
                rows.append(result)
    finally:
        pool.close()
        pool.join()
    return rows


def _run_one_gmsh_worker(row_dict: dict[str, Any], mesh_dir: Path, config: dict[str, Any], step_dir: Path) -> dict[str, Any]:
    """Worker entry point that imports gmsh inside a subprocess."""
    try:
        import gmsh  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return _gmsh_import_failure_row(pd.Series(row_dict), exc)
    return _run_one_gmsh(pd.Series(row_dict), gmsh, mesh_dir, config, step_dir)


def _gmsh_import_failure_row(row: pd.Series, exc: Exception) -> dict[str, Any]:
    result = _run_row_base(row)
    result.update(
        {
            "gmsh_success": False,
            "gmsh_error": (
                f"Gmsh Import fehlgeschlagen: {type(exc).__name__}: {exc}. "
                "Installationshinweis: pip install gmsh"
            ),
            "runtime_sec": 0.0,
            "mesh_file": "",
            "mesh_dimension": np.nan,
            "status": "gmsh_import_failed",
        }
    )
    return result


def _run_row_base(row: pd.Series) -> dict[str, Any]:
    result = {
        "run_id": row.get("run_id"),
        "file": row.get("file"),
        "candidate_id": row.get("candidate_id"),
    }
    result.update({key: row.get(key) for key in PARAMETER_COLUMNS})
    return result


def _run_one_gmsh(row: pd.Series, gmsh: Any, mesh_dir: Path, config: dict[str, Any], step_dir: Path) -> dict[str, Any]:
    result = _run_row_base(row)
    start = time.perf_counter()
    initialized = False
    mesh_file = mesh_dir / f"{Path(str(row['file'])).stem}__{row['candidate_id']}.msh"
    try:
        step_path = Path(str(row.get("file_path", "")))
        if not step_path.exists():
            step_path = step_dir / str(row["file"])
        if not step_path.exists():
            raise FileNotFoundError(f"STEP-Datei nicht gefunden: {step_path}")

        gmsh.initialize()
        initialized = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(Path(str(row["file"])).stem[:64])
        gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()
        _apply_gmsh_options(gmsh, row)

        bbox = _gmsh_model_bbox(gmsh)
        diag = float(np.linalg.norm([bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]]))
        mesh_min = max(float(row["meshSizeMinFactor"]) * diag, 1e-12)
        mesh_max = max(float(row["meshSizeMaxFactor"]) * mesh_min, mesh_min)
        gmsh.option.setNumber("Mesh.MeshSizeMin", mesh_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_max)
        dimension = int(config.get("sweep", {}).get("mesh_dimension", 3))
        gmsh.model.mesh.generate(dimension)
        if bool(row.get("optimize", True)):
            try:
                gmsh.model.mesh.optimize("Netgen")
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Gmsh-Optimierung fehlgeschlagen (%s): %s", row.get("run_id"), exc)
        gmsh.write(str(mesh_file))
        result.update(
            {
                "gmsh_success": True,
                "gmsh_error": "",
                "runtime_sec": time.perf_counter() - start,
                "mesh_file": str(mesh_file),
                "mesh_dimension": dimension,
                "status": "success",
            }
        )
    except Exception as exc:  # noqa: BLE001 - persisted as run status
        result.update(
            {
                "gmsh_success": False,
                "gmsh_error": f"{type(exc).__name__}: {exc}",
                "runtime_sec": time.perf_counter() - start,
                "mesh_file": str(mesh_file) if mesh_file.exists() else "",
                "mesh_dimension": np.nan,
                "status": "failed",
            }
        )
        LOGGER.warning("Gmsh-Lauf fehlgeschlagen (%s): %s", row.get("run_id"), exc)
    finally:
        if initialized:
            gmsh.finalize()
    return result


def _apply_gmsh_options(gmsh: Any, row: pd.Series) -> None:
    gmsh.option.setNumber("Mesh.SaveAll", 1)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", int(row.get("curvaturePoints", 0) or 0))
    gmsh.option.setNumber("Geometry.OCCFixSmallEdges", 1 if float(row.get("smallFeatureToleranceRelative", 0.0)) > 0 else 0)
    gmsh.option.setNumber("Geometry.OCCFixSmallFaces", 1 if float(row.get("smallFeatureToleranceRelative", 0.0)) > 0 else 0)
    if bool(row.get("keepWireEdges", False)):
        gmsh.option.setNumber("Geometry.OCCMakeSolids", 1)


def _gmsh_model_bbox(gmsh: Any) -> tuple[float, float, float, float, float, float]:
    mins: list[tuple[float, float, float]] = []
    maxs: list[tuple[float, float, float]] = []
    for dim, tag in gmsh.model.getEntities():
        try:
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        except Exception:
            continue
        mins.append((xmin, ymin, zmin))
        maxs.append((xmax, ymax, zmax))
    if not mins:
        return (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    low = np.min(np.asarray(mins), axis=0)
    high = np.max(np.asarray(maxs), axis=0)
    return (float(low[0]), float(low[1]), float(low[2]), float(high[0]), float(high[1]), float(high[2]))


def build_sweep_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Build sweep using configured paths."""
    return build_sweep_plan(
        configured_path(config, "processed_dir") / "geometry_features.parquet",
        configured_path(config, "processed_dir") / "sweep_plan.parquet",
        config,
    )


def run_sweep_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Run sweep using configured paths."""
    return run_sweep(
        configured_path(config, "processed_dir") / "sweep_plan.parquet",
        configured_path(config, "step_dir"),
        configured_path(config, "processed_dir"),
        config,
    )
