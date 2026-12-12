"""STEP geometry feature extraction with optional CAD backends."""

from __future__ import annotations

import logging
import math
import importlib.util
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .archive_utils import find_step_files, limit_files, prepare_step_source
from .config import configured_path, resolve_path
from .io_utils import read_dataframe, write_csv_and_parquet

LOGGER = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "file",
    "file_path",
    "file_size_bytes",
    "import_success",
    "import_backend",
    "import_error",
    "bbox_dx",
    "bbox_dy",
    "bbox_dz",
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "vertex_count",
    "solid_count",
    "shell_count",
    "compound_count",
    "estimated_volume",
    "estimated_surface_area",
    "edge_length_min",
    "edge_length_p05",
    "edge_length_median",
    "edge_length_p95",
    "edge_length_max",
    "face_area_min",
    "face_area_p05",
    "face_area_median",
    "face_area_p95",
    "face_area_max",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "curved_entity_count",
    "curved_entity_ratio",
    "circle_radius_count",
    "circle_radius_min",
    "circle_radius_median",
    "cylinder_radius_count",
    "cylinder_radius_min",
    "cylinder_radius_median",
    "topology_complexity_score",
    "geometry_quality_flags",
]

NUMERIC_FEATURE_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column
    not in {
        "file",
        "file_path",
        "import_success",
        "import_backend",
        "import_error",
        "geometry_quality_flags",
    }
]


def discover_step_files(
    step_dir: str | Path,
    config: dict[str, Any] | None = None,
    force_extract: bool = False,
    max_files: int | None = None,
) -> list[Path]:
    """Return STEP files recursively, extracting archives when needed."""
    root = Path(step_dir)
    if not root.exists():
        raise FileNotFoundError(f"STEP-Ordner nicht gefunden: {root}")
    files = limit_files(find_step_files(root), max_files)
    if not files:
        extraction_root = (
            configured_path(config, "raw_dir") / "extracted_step_archives"
            if config is not None
            else root.parent / "extracted_step_archives"
        )
        files, extracted_roots = prepare_step_source(
            root,
            extraction_root,
            force_extract=force_extract,
            max_files=max_files,
        )
        if extracted_roots:
            LOGGER.info("STEP-Archive vorbereitet: %d Dateien aus %d Zielordnern", len(files), len(extracted_roots))
    return files


def _base_row(path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {column: np.nan for column in FEATURE_COLUMNS}
    row.update(
        {
            "file": path.name,
            "file_path": str(path),
            "file_size_bytes": path.stat().st_size if path.exists() else np.nan,
            "import_success": False,
            "import_backend": "",
            "import_error": "",
            "geometry_quality_flags": "",
        }
    )
    return row


def _percentiles(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if arr.size == 0:
        return {"min": np.nan, "p05": np.nan, "median": np.nan, "p95": np.nan, "max": np.nan}
    return {
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _finalize_derived(row: dict[str, Any]) -> dict[str, Any]:
    dx = _to_float(row.get("bbox_dx"))
    dy = _to_float(row.get("bbox_dy"))
    dz = _to_float(row.get("bbox_dz"))
    dims = np.asarray([dx, dy, dz], dtype=float)
    finite_dims = dims[np.isfinite(dims) & (dims > 0)]
    if finite_dims.size:
        row["bbox_diag"] = float(np.linalg.norm(np.nan_to_num(dims, nan=0.0)))
        row["bbox_aspect_ratio"] = float(np.max(finite_dims) / max(np.min(finite_dims), 1e-12))

    small_edge = _to_float(row.get("edge_length_p05"))
    small_face = _to_float(row.get("face_area_p05"))
    candidates = []
    if math.isfinite(small_edge) and small_edge > 0:
        candidates.append(small_edge)
    if math.isfinite(small_face) and small_face > 0:
        candidates.append(math.sqrt(small_face))
    if candidates:
        row["small_feature_size_estimate"] = float(min(candidates))
    diag = _to_float(row.get("bbox_diag"))
    small = _to_float(row.get("small_feature_size_estimate"))
    if math.isfinite(diag) and diag > 0 and math.isfinite(small):
        row["small_feature_ratio_to_bbox"] = float(small / diag)

    curved = _to_float(row.get("curved_entity_count"), 0.0)
    edges = _to_float(row.get("edge_count"), 0.0)
    faces = _to_float(row.get("face_count"), 0.0)
    denom = max(edges + faces, 1.0)
    if math.isfinite(curved):
        row["curved_entity_ratio"] = float(curved / denom)

    counts = [
        _to_float(row.get("face_count"), 0.0),
        _to_float(row.get("edge_count"), 0.0),
        _to_float(row.get("vertex_count"), 0.0),
        _to_float(row.get("solid_count"), 0.0),
    ]
    row["topology_complexity_score"] = float(sum(math.log1p(max(0.0, count)) for count in counts))
    row["geometry_quality_flags"] = _quality_flags(row)
    return row


def _to_float(value: Any, default: float = np.nan) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        return result
    except (TypeError, ValueError):
        return default


def _quality_flags(row: dict[str, Any]) -> str:
    flags: list[str] = []
    if not row.get("import_success", False):
        flags.append("import_failed")
    diag = _to_float(row.get("bbox_diag"))
    if not math.isfinite(diag) or diag <= 0:
        flags.append("invalid_bbox")
    aspect = _to_float(row.get("bbox_aspect_ratio"))
    if math.isfinite(aspect) and aspect > 1_000:
        flags.append("extreme_bbox_aspect")
    small_ratio = _to_float(row.get("small_feature_ratio_to_bbox"))
    if math.isfinite(small_ratio) and small_ratio < 1e-4:
        flags.append("very_small_features")
    return ";".join(flags)


def _extract_with_freecad(path: Path) -> dict[str, Any]:
    import FreeCAD  # type: ignore[import-not-found]
    import Part  # type: ignore[import-not-found]

    _ = FreeCAD
    shape = Part.Shape()
    shape.read(str(path))

    row = _base_row(path)
    bbox = shape.BoundBox
    row.update(
        {
            "import_success": True,
            "import_backend": "freecad",
            "bbox_dx": float(bbox.XLength),
            "bbox_dy": float(bbox.YLength),
            "bbox_dz": float(bbox.ZLength),
            "face_count": len(shape.Faces),
            "edge_count": len(shape.Edges),
            "vertex_count": len(shape.Vertexes),
            "solid_count": len(shape.Solids),
            "shell_count": len(shape.Shells),
            "compound_count": len(shape.Compounds),
            "estimated_volume": float(getattr(shape, "Volume", np.nan)),
            "estimated_surface_area": float(getattr(shape, "Area", np.nan)),
        }
    )

    edge_lengths = [float(getattr(edge, "Length", np.nan)) for edge in shape.Edges]
    edge_stats = _percentiles(edge_lengths)
    row.update({f"edge_length_{key}": value for key, value in edge_stats.items()})

    face_areas = [float(getattr(face, "Area", np.nan)) for face in shape.Faces]
    face_stats = _percentiles(face_areas)
    row.update({f"face_area_{key}": value for key, value in face_stats.items()})

    curved_count = 0
    circle_radii: list[float] = []
    cylinder_radii: list[float] = []
    for edge in shape.Edges:
        curve = getattr(edge, "Curve", None)
        curve_name = type(curve).__name__.lower()
        if curve is not None and "line" not in curve_name:
            curved_count += 1
        radius = getattr(curve, "Radius", None)
        if radius is not None and np.isfinite(radius):
            circle_radii.append(float(radius))
    for face in shape.Faces:
        surface = getattr(face, "Surface", None)
        surface_name = type(surface).__name__.lower()
        if surface is not None and ("plane" not in surface_name):
            curved_count += 1
        radius = getattr(surface, "Radius", None)
        if radius is not None and np.isfinite(radius):
            cylinder_radii.append(float(radius))

    row["curved_entity_count"] = curved_count
    row["circle_radius_count"] = len(circle_radii)
    circle_stats = _percentiles(circle_radii)
    row["circle_radius_min"] = circle_stats["min"]
    row["circle_radius_median"] = circle_stats["median"]
    row["cylinder_radius_count"] = len(cylinder_radii)
    cylinder_stats = _percentiles(cylinder_radii)
    row["cylinder_radius_min"] = cylinder_stats["min"]
    row["cylinder_radius_median"] = cylinder_stats["median"]
    return _finalize_derived(row)


def _extract_with_gmsh(path: Path) -> dict[str, Any]:
    import gmsh  # type: ignore[import-not-found]

    row = _base_row(path)
    initialized = False
    try:
        gmsh.initialize()
        initialized = True
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(path.stem[:64])
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        entities = gmsh.model.getEntities()
        by_dim = {dim: [tag for entity_dim, tag in entities if entity_dim == dim] for dim in range(4)}

        mins: list[tuple[float, float, float]] = []
        maxs: list[tuple[float, float, float]] = []
        for dim, tag in entities:
            try:
                xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
            except Exception:
                continue
            mins.append((xmin, ymin, zmin))
            maxs.append((xmax, ymax, zmax))
        if mins and maxs:
            low = np.min(np.asarray(mins, dtype=float), axis=0)
            high = np.max(np.asarray(maxs, dtype=float), axis=0)
            row["bbox_dx"], row["bbox_dy"], row["bbox_dz"] = (high - low).tolist()

        row.update(
            {
                "import_success": True,
                "import_backend": "gmsh",
                "vertex_count": len(by_dim.get(0, [])),
                "edge_count": len(by_dim.get(1, [])),
                "face_count": len(by_dim.get(2, [])),
                "solid_count": len(by_dim.get(3, [])),
                "curved_entity_count": np.nan,
            }
        )
        return _finalize_derived(row)
    finally:
        if initialized:
            gmsh.finalize()


def extract_one(path: Path, backend_priority: list[str] | None = None) -> dict[str, Any]:
    """Extract features for one STEP file."""
    errors: list[str] = []
    for backend in backend_priority or ["freecad", "gmsh"]:
        try:
            if backend == "freecad":
                return _extract_with_freecad(path)
            if backend == "gmsh":
                return _extract_with_gmsh(path)
        except Exception as exc:  # noqa: BLE001 - persisted as row status
            errors.append(f"{backend}: {type(exc).__name__}: {exc}")
            LOGGER.warning("Feature-Import fehlgeschlagen (%s, %s): %s", backend, path.name, exc)
    row = _base_row(path)
    row["import_error"] = " | ".join(errors) if errors else "no backend attempted"
    return _finalize_derived(row)


def _extract_one_worker(path_str: str, backend_priority: list[str]) -> dict[str, Any]:
    """Process-pool wrapper for one STEP import."""
    path = Path(path_str)
    try:
        return extract_one(path, backend_priority=backend_priority)
    except Exception as exc:  # noqa: BLE001 - persisted as import status
        row = _base_row(path)
        row["import_error"] = f"worker: {type(exc).__name__}: {exc}"
        return _finalize_derived(row)


def available_backends(backend_priority: list[str]) -> list[str]:
    """Filter configured CAD backends by import availability, logging each miss once."""
    required_modules = {
        "freecad": ["FreeCAD", "Part"],
        "gmsh": ["gmsh"],
    }
    available: list[str] = []
    for backend in backend_priority:
        modules = required_modules.get(backend, [])
        missing = [module for module in modules if importlib.util.find_spec(module) is None]
        if missing:
            LOGGER.warning(
                "Geometrie-Backend '%s' ist in dieser Python-Umgebung nicht verfügbar "
                "(fehlende Module: %s) und wird für diesen Lauf übersprungen.",
                backend,
                ", ".join(missing),
            )
            continue
        available.append(backend)
    if not available:
        LOGGER.error("Kein Geometrie-Backend verfügbar. Installiere FreeCAD-Python oder gmsh.")
    return available


def extract_features(
    step_dir: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
    force: bool = False,
    max_files: int | None = None,
) -> pd.DataFrame:
    """Extract geometry features for a directory of STEP files."""
    resolved_step_dir = resolve_path(config, step_dir)
    resolved_out_dir = resolve_path(config, out_dir)
    config_limit = config.get("step_source", {}).get("max_step_files")
    effective_max_files = max_files if max_files is not None else config_limit
    files = discover_step_files(
        resolved_step_dir,
        config=config,
        force_extract=force,
        max_files=effective_max_files,
    )
    output_path = resolved_out_dir / "geometry_features.parquet"
    existing = pd.DataFrame(columns=FEATURE_COLUMNS)
    done_paths: set[str] = set()
    if output_path.exists() and not force and config.get("resume", {}).get("enabled", True):
        existing = read_dataframe(output_path)
        if "file_path" in existing.columns:
            done_paths = set(existing["file_path"].astype(str))
        LOGGER.info("Resume aktiv: %d vorhandene Feature-Zeilen", len(existing))

    configured_backends = config.get("geometry", {}).get("backend_priority", ["freecad", "gmsh"])
    backend_priority = available_backends(configured_backends)
    timeout_sec = config.get("geometry", {}).get("import_timeout_sec")
    timeout_sec = float(timeout_sec) if timeout_sec is not None else None
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(processes=1) if timeout_sec and timeout_sec > 0 else None
    new_rows = []
    try:
        for index, path in enumerate(files, start=1):
            path_str = str(path)
            if path_str in done_paths:
                continue
            LOGGER.info("Extrahiere Geometriefeatures %d/%d: %s", index, len(files), path.name)
            if pool is None:
                new_rows.append(extract_one(path, backend_priority=backend_priority))
                continue
            async_result = pool.apply_async(_extract_one_worker, (path_str, backend_priority))
            try:
                new_rows.append(async_result.get(timeout=timeout_sec))
            except mp.TimeoutError:
                LOGGER.warning(
                    "Feature-Import Timeout nach %.1fs: %s",
                    timeout_sec,
                    path.name,
                )
                pool.terminate()
                pool.join()
                pool = ctx.Pool(processes=1)
                row = _base_row(path)
                row["import_error"] = f"timeout after {timeout_sec:.1f}s"
                new_rows.append(_finalize_derived(row))
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    result = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    for column in FEATURE_COLUMNS:
        if column not in result.columns:
            result[column] = np.nan
    result = result[FEATURE_COLUMNS]
    write_csv_and_parquet(result, resolved_out_dir, "geometry_features")
    return result


def extract_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Extract features using configured paths."""
    return extract_features(configured_path(config, "step_dir"), configured_path(config, "processed_dir"), config)
