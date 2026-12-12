"""Mesh analysis based on meshio."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import configured_path, resolve_path
from .gmsh_sweep import PARAMETER_COLUMNS
from .io_utils import read_dataframe, write_dataframe

LOGGER = logging.getLogger(__name__)

MESH_FEATURE_COLUMNS = [
    "run_id",
    "file",
    "candidate_id",
    *PARAMETER_COLUMNS,
    "gmsh_success",
    "runtime_sec",
    "mesh_file",
    "mesh_success",
    "mesh_error",
    "node_count",
    "element_count",
    "cell_count_tetra",
    "cell_count_triangle",
    "mesh_bbox_diag",
    "aspect_quality_min",
    "aspect_quality_p05",
    "aspect_quality_mean",
    "aspect_quality_median",
    "aspect_ratio_p95",
    "aspect_ratio_max",
    "bad_aspect_ratio_ratio_gt_5",
    "bad_aspect_ratio_ratio_gt_10",
    "tetra_volume_min",
    "tetra_volume_p05",
    "tetra_volume_median",
    "triangle_area_min",
    "triangle_area_p05",
    "triangle_area_median",
    "status",
]


def analyze_meshes(
    runs_path: str | Path,
    out_dir: str | Path,
    config: dict[str, Any],
    force: bool = False,
) -> pd.DataFrame:
    """Analyze meshes referenced by gmsh_runs."""
    runs = read_dataframe(resolve_path(config, runs_path))
    if runs.empty:
        raise ValueError("gmsh_runs ist leer; Mesh-Analyse kann nicht ausgeführt werden.")
    output = resolve_path(config, out_dir) / "mesh_features.parquet"
    existing = pd.DataFrame(columns=MESH_FEATURE_COLUMNS)
    done = set()
    if output.exists() and not force and config.get("resume", {}).get("enabled", True):
        existing = read_dataframe(output)
        if "run_id" in existing.columns:
            done = set(existing["run_id"].astype(str))

    rows = []
    for _, run in runs.iterrows():
        rid = str(run.get("run_id", ""))
        if rid in done:
            continue
        rows.append(_analyze_one_run(run))
    result = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    for column in MESH_FEATURE_COLUMNS:
        if column not in result.columns:
            result[column] = np.nan
    result = result[MESH_FEATURE_COLUMNS]
    write_dataframe(result, output)
    write_dataframe(result, output.with_suffix(".csv"))
    return result


def _base_mesh_row(run: pd.Series) -> dict[str, Any]:
    row = {
        "run_id": run.get("run_id"),
        "file": run.get("file"),
        "candidate_id": run.get("candidate_id"),
        "gmsh_success": bool(run.get("gmsh_success", False)),
        "runtime_sec": run.get("runtime_sec", np.nan),
        "mesh_file": run.get("mesh_file", ""),
        "mesh_success": False,
        "mesh_error": "",
        "status": "not_analyzed",
    }
    row.update({key: run.get(key) for key in PARAMETER_COLUMNS})
    for column in MESH_FEATURE_COLUMNS:
        row.setdefault(column, np.nan)
    return row


def _analyze_one_run(run: pd.Series) -> dict[str, Any]:
    row = _base_mesh_row(run)
    if not bool(run.get("gmsh_success", False)):
        row["mesh_error"] = str(run.get("gmsh_error", "gmsh_failed"))
        row["status"] = "gmsh_failed"
        return row
    mesh_file = Path(str(run.get("mesh_file", "")))
    if not mesh_file.exists():
        row["mesh_error"] = f"Mesh-Datei nicht gefunden: {mesh_file}"
        row["status"] = "mesh_missing"
        return row

    try:
        import meshio

        mesh = meshio.read(mesh_file)
        points = np.asarray(mesh.points, dtype=float)
        if points.size == 0:
            raise ValueError("Mesh enthält keine Punkte.")
        tetra = _collect_cells(mesh, "tetra")
        triangles = _collect_cells(mesh, "triangle")
        element_count = sum(len(block.data) for block in mesh.cells)
        if element_count == 0:
            raise ValueError("Mesh enthält keine Elemente.")

        tetra_volumes = _tetra_volumes(points, tetra) if len(tetra) else np.asarray([], dtype=float)
        triangle_areas = _triangle_areas(points, triangles) if len(triangles) else np.asarray([], dtype=float)
        tetra_ratios = _cell_aspect_ratios(points, tetra) if len(tetra) else np.asarray([], dtype=float)
        triangle_ratios = _cell_aspect_ratios(points, triangles) if len(triangles) else np.asarray([], dtype=float)
        ratios = np.concatenate([tetra_ratios, triangle_ratios])
        qualities = np.where(np.isfinite(ratios) & (ratios > 0), 1.0 / ratios, np.nan)

        bbox = np.max(points, axis=0) - np.min(points, axis=0)
        row.update(
            {
                "mesh_success": True,
                "mesh_error": "",
                "node_count": int(len(points)),
                "element_count": int(element_count),
                "cell_count_tetra": int(len(tetra)),
                "cell_count_triangle": int(len(triangles)),
                "mesh_bbox_diag": float(np.linalg.norm(bbox)),
                "aspect_quality_min": _nan_percentile(qualities, 0),
                "aspect_quality_p05": _nan_percentile(qualities, 5),
                "aspect_quality_mean": _nan_mean(qualities),
                "aspect_quality_median": _nan_percentile(qualities, 50),
                "aspect_ratio_p95": _nan_percentile(ratios, 95),
                "aspect_ratio_max": _nan_percentile(ratios, 100),
                "bad_aspect_ratio_ratio_gt_5": float(np.mean(ratios > 5)) if ratios.size else np.nan,
                "bad_aspect_ratio_ratio_gt_10": float(np.mean(ratios > 10)) if ratios.size else np.nan,
                "tetra_volume_min": _nan_percentile(tetra_volumes, 0),
                "tetra_volume_p05": _nan_percentile(tetra_volumes, 5),
                "tetra_volume_median": _nan_percentile(tetra_volumes, 50),
                "triangle_area_min": _nan_percentile(triangle_areas, 0),
                "triangle_area_p05": _nan_percentile(triangle_areas, 5),
                "triangle_area_median": _nan_percentile(triangle_areas, 50),
                "status": "success",
            }
        )
    except Exception as exc:  # noqa: BLE001 - stored as row status
        row["mesh_error"] = f"{type(exc).__name__}: {exc}"
        row["status"] = "mesh_analysis_failed"
        LOGGER.warning("Mesh-Analyse fehlgeschlagen (%s): %s", run.get("run_id"), exc)
    return row


def _collect_cells(mesh: Any, prefix: str) -> np.ndarray:
    cells = [np.asarray(block.data, dtype=int) for block in mesh.cells if block.type.startswith(prefix)]
    if not cells:
        cols = 4 if prefix == "tetra" else 3
        return np.empty((0, cols), dtype=int)
    min_cols = min(block.shape[1] for block in cells)
    base_cols = 4 if prefix == "tetra" else 3
    cols = min(min_cols, base_cols)
    return np.vstack([block[:, :cols] for block in cells])


def _cell_aspect_ratios(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    if len(cells) == 0:
        return np.asarray([], dtype=float)
    coords = points[cells]
    ratios = []
    for cell in coords:
        edge_lengths = []
        for i in range(len(cell)):
            for j in range(i + 1, len(cell)):
                edge_lengths.append(np.linalg.norm(cell[i] - cell[j]))
        arr = np.asarray(edge_lengths, dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if arr.size == 0:
            ratios.append(np.nan)
        else:
            ratios.append(float(np.max(arr) / max(np.min(arr), 1e-12)))
    return np.asarray(ratios, dtype=float)


def _tetra_volumes(points: np.ndarray, tetra: np.ndarray) -> np.ndarray:
    if len(tetra) == 0:
        return np.asarray([], dtype=float)
    p = points[tetra[:, :4]]
    volumes = np.abs(np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))) / 6.0
    return volumes.astype(float)


def _triangle_areas(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    if len(triangles) == 0:
        return np.asarray([], dtype=float)
    p = points[triangles[:, :3]]
    areas = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2.0
    return areas.astype(float)


def _nan_percentile(values: np.ndarray, percentile: float) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.percentile(arr, percentile))


def _nan_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def analyze_meshes_from_config(config: dict[str, Any]) -> pd.DataFrame:
    """Analyze meshes using configured paths."""
    return analyze_meshes(
        configured_path(config, "processed_dir") / "gmsh_runs.parquet",
        configured_path(config, "processed_dir"),
        config,
    )
