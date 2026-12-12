# %% [markdown]
# # Block 1/3 - Geometrie laden, pruefen, Feature-Basis erzeugen
#
# Ziel:
# - `step_geometry_features.csv` laden
# - numerische Spalten bereinigen
# - kompakte Qualitaets-/Feature-Uebersicht exportieren
# - `used_geometry_features.csv` als gemeinsame Feature-Liste erzeugen

# %%
from __future__ import annotations

import os
import re
import sys
import time
import zipfile
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from google.colab import files as colab_files


def show(obj):
    display(obj)


def ensure_package(package_name: str, import_name: str | None = None):
    import_name = import_name or package_name
    try:
        __import__(import_name)
        return
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package_name])


OUTPUT_DIR = Path("functional_step_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional eintragen, wenn die CSV bereits im Colab-Dateisystem liegt.
GEOMETRY_CSV = ""

GEOMETRY_META_COLS = {
    "file",
    "status",
    "backend",
    "error",
    "suggested_detection_mode_hint",
    "suggestion_notes",
    "step_parser_note",
}

CORE_FEATURES = [
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
    "vertex_count",
    "effective_edge_length_min",
    "effective_edge_length_p05",
    "effective_edge_length_median",
    "edge_length_min",
    "edge_length_p05",
    "edge_length_median",
    "edge_length_p90",
    "edge_length_max",
    "face_area_min",
    "face_area_p05",
    "face_area_median",
    "face_area_p90",
    "face_area_p99",
    "face_aspect_proxy_mean",
    "face_aspect_proxy_p90",
    "face_aspect_proxy_p95",
    "face_aspect_proxy_p99",
    "face_aspect_proxy_max",
    "circle_radius_count",
    "circle_radius_min",
    "circle_radius_median",
    "cylinder_radius_count",
    "cylinder_radius_min",
    "cylinder_radius_median",
    "curved_entity_count",
    "curved_entity_ratio",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "surface_area",
    "volume",
]

EXCLUDED_GEOMETRY_FEATURE_COLUMNS = {
    "file_size_bytes",
    "geometry_noise_floor",
    "suggested_small_feature_tolerance_start",
    "suggested_min_aspect_ratio_start",
}

EXCLUDED_GEOMETRY_FEATURE_PREFIXES = (
    "mesh_",
    "aspect_",
    "bad_aspect_",
    "tetra_",
    "triangle_",
    "cell_count_",
    "quality_",
    "bbox_min_",
    "bbox_max_",
    "param_",
    "gmsh_",
    "runtime_",
)

MIN_RULE_GROUP_SIZE = 5
RELATIVE_IQR_EPS = 1.0e-9


def upload_single_csv() -> str:
    print("Bitte `step_geometry_features.csv` hochladen.")
    uploaded = colab_files.upload()
    csv_files = [name for name in uploaded if name.lower().endswith(".csv")]
    if not csv_files:
        raise ValueError("Keine CSV hochgeladen.")
    return csv_files[0]


def load_geometry(csv_path: str | None = None) -> pd.DataFrame:
    path = csv_path or GEOMETRY_CSV or upload_single_csv()
    df = pd.read_csv(path)
    df["file"] = df["file"].astype(str).map(os.path.basename)

    for col in df.columns:
        if col not in GEOMETRY_META_COLS:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > 0:
                df[col] = converted

    return df


def numeric_geometry_features(df: pd.DataFrame) -> list[str]:
    features = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col in GEOMETRY_META_COLS:
            continue
        if col in EXCLUDED_GEOMETRY_FEATURE_COLUMNS:
            continue
        if col.startswith(EXCLUDED_GEOMETRY_FEATURE_PREFIXES):
            continue
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < 3:
            continue
        if values.nunique(dropna=True) <= 1:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        scale = max(abs(float(values.median())), abs(float(q1)), abs(float(q3)), 1.0)
        if pd.isna(iqr) or iqr <= scale * RELATIVE_IQR_EPS:
            continue
        features.append(col)
    return features


def iqr_outlier_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in df.columns:
            continue
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr <= 0 or pd.isna(iqr):
            continue
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        mask = (df[col] < low) | (df[col] > high)
        cols = ["file", col]
        if "suggested_detection_mode_hint" in df.columns:
            cols.insert(1, "suggested_detection_mode_hint")
        tmp = df.loc[mask, cols].copy()
        tmp["outlier_feature"] = col
        tmp["low_threshold"] = low
        tmp["high_threshold"] = high
        rows.append(tmp)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


geom = load_geometry()
geometry_features = numeric_geometry_features(geom)

pd.DataFrame({"geometry_feature": geometry_features}).to_csv(
    OUTPUT_DIR / "used_geometry_features.csv", index=False
)

missing = geom.isna().mean().sort_values(ascending=False).to_frame("missing_ratio")
missing[missing["missing_ratio"] > 0].to_csv(OUTPUT_DIR / "missing_values.csv")

feature_cols = [c for c in CORE_FEATURES if c in geom.columns]
desc = geom[feature_cols].describe(
    percentiles=[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).T
desc.to_csv(OUTPUT_DIR / "feature_descriptive_statistics.csv")

important_cols = [
    c
    for c in [
        "file",
        "suggested_detection_mode_hint",
        "bbox_diag",
        "bbox_aspect_ratio",
        "face_count",
        "edge_count",
        "small_feature_size_estimate",
        "small_feature_ratio_to_bbox",
        "face_aspect_proxy_p95",
        "face_aspect_proxy_p99",
        "curved_entity_ratio",
        "circle_radius_min",
        "cylinder_radius_min",
    ]
    if c in geom.columns
]
geom[important_cols].to_csv(OUTPUT_DIR / "important_geometry_features.csv", index=False)

if "suggested_detection_mode_hint" in geom.columns:
    geom["suggested_detection_mode_hint"].value_counts(dropna=False).to_frame("count").to_csv(
        OUTPUT_DIR / "detection_hint_counts.csv"
    )
    geom.groupby("suggested_detection_mode_hint")[feature_cols].median(numeric_only=True).to_csv(
        OUTPUT_DIR / "feature_medians_by_detection_hint.csv"
    )

outlier_cols = [
    "small_feature_ratio_to_bbox",
    "face_aspect_proxy_p95",
    "face_aspect_proxy_p99",
    "bbox_aspect_ratio",
    "curved_entity_ratio",
    "degenerate_edge_ratio_lt_noise_floor",
]
outliers = iqr_outlier_table(geom, outlier_cols)
outliers.to_csv(OUTPUT_DIR / "iqr_outliers.csv", index=False)

print("Geometrie geladen:", geom.shape)
print("Verwendbare numerische Geometriefeatures:", len(geometry_features))
print("Doppelte Dateinamen:", int(geom["file"].duplicated().sum()))
show(geom[important_cols].head())
show(desc.head(20))


# %% [markdown]
# # Block 2/3 - Meshes auswerten oder schlanken Gmsh-Sweep ausfuehren
#
# Ziel:
# - STEP-Dateien durch Gmsh fahren
# - optional vorhandene `.msh` Dateien auslesen, wenn `MESH_SOURCE = "upload_msh"` gesetzt wird
# - Meshqualitaet einheitlich messen
# - `mesh_score` berechnen
# - pro STEP-Datei den besten Parametersatz exportieren
#
# `MESH_SOURCE`:
# - `"run_gmsh"`: STEP-Dateien hochladen/lokal setzen und Gmsh-Sweep ausfuehren
# - `"upload_msh"`: vorhandene `.msh`/ZIP auswerten, ohne neu zu meshen

# %%
ensure_package("meshio")
import meshio


MESH_SOURCE = "run_gmsh"  # "run_gmsh" oder "upload_msh"

# Optional setzen, wenn Dateien bereits im Colab-Dateisystem liegen.
MSH_INPUT_PATH = ""
STEP_INPUT_PATH = ""

MESH_INPUT_DIR = OUTPUT_DIR / "uploaded_msh_files"
STEP_INPUT_DIR = OUTPUT_DIR / "step_inputs"
GMSH_OUTPUT_DIR = OUTPUT_DIR / "gmsh_mesh_outputs"
for folder in [MESH_INPUT_DIR, STEP_INPUT_DIR, GMSH_OUTPUT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RUN_FULL_GMSH_SWEEP = False
MAX_GMSH_RUNS = 500
RUNS_PER_FILE = 12

KEEP_WIRE_EDGES_VALUES = [False, True]
SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00]


def collect_input_files(
    input_path: str,
    destination: Path,
    allowed_extensions: tuple[str, ...],
    upload_message: str,
) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)

    if input_path:
        path = Path(input_path)
        if path.is_dir():
            source_paths = [p for p in path.rglob("*") if p.suffix.lower() in allowed_extensions]
            return sorted(str(p) for p in source_paths)
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                zf.extractall(destination)
        elif path.suffix.lower() in allowed_extensions:
            shutil.copy(path, destination / path.name)
        else:
            raise ValueError(f"Nicht unterstuetzter Eingabepfad: {path}")

    else:
        print(upload_message)
        uploaded = colab_files.upload()
        for name in uploaded:
            lower = name.lower()
            if lower.endswith(".zip"):
                with zipfile.ZipFile(name, "r") as zf:
                    zf.extractall(destination)
            elif lower.endswith(allowed_extensions):
                shutil.copy(name, destination / os.path.basename(name))
    found = [
        str(p)
        for p in destination.rglob("*")
        if p.is_file() and p.suffix.lower() in allowed_extensions
    ]
    return sorted(found)


def decode_number_token(token: str) -> float:
    return float(token.replace("m", "-").replace("p", "."))


def infer_step_file_from_msh(mesh_path: str) -> str:
    stem = Path(mesh_path).stem
    if "_run" in stem:
        stem = stem.split("_run")[0]
    return stem + ".step"


def parse_params_from_mesh_name(mesh_file: str) -> dict:
    name = Path(mesh_file).stem
    out = {}

    wire = re.search(r"_wire([01])(?:_|$)", name)
    if wire:
        out["keepWireEdges"] = bool(int(wire.group(1)))

    rtol = re.search(r"_rtol([^_]+)", name)
    if rtol:
        try:
            out["smallFeatureToleranceRelative"] = decode_number_token(rtol.group(1))
        except ValueError:
            pass

    mode = re.search(r"_mode(.+?)(?:_usear|_ar|$)", name)
    if mode:
        out["detectionMode"] = mode.group(1)

    return out


def stat_dict(prefix: str, values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {
            f"{prefix}_count": 0,
            f"{prefix}_min": np.nan,
            f"{prefix}_p05": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_mean": np.nan,
            f"{prefix}_p95": np.nan,
            f"{prefix}_max": np.nan,
        }
    return {
        f"{prefix}_count": int(len(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_p05": float(np.percentile(values, 5)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_p95": float(np.percentile(values, 95)),
        f"{prefix}_max": float(np.max(values)),
    }


def edge_aspect_quality(points: np.ndarray, cells: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    if cells is None or len(cells) == 0:
        return np.array([])
    p = points[cells]
    lengths = [np.linalg.norm(p[:, i, :] - p[:, j, :], axis=1) for i, j in pairs]
    lengths = np.vstack(lengths).T
    return np.min(lengths, axis=1) / np.maximum(np.max(lengths, axis=1), 1e-15)


def tetra_volumes(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    if cells is None or len(cells) == 0:
        return np.array([])
    p = points[cells[:, :4]]
    return np.abs(
        np.einsum(
            "ij,ij->i",
            p[:, 1] - p[:, 0],
            np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]),
        )
    ) / 6.0


def triangle_areas(points: np.ndarray, cells: np.ndarray) -> np.ndarray:
    if cells is None or len(cells) == 0:
        return np.array([])
    p = points[cells[:, :3]]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)


def analyze_msh(mesh_path: str) -> dict:
    row = {
        "mesh_file": os.path.basename(mesh_path),
        "mesh_path": mesh_path,
        "file": infer_step_file_from_msh(mesh_path),
        "mesh_success": False,
        "error": "",
    }
    row.update(parse_params_from_mesh_name(mesh_path))

    try:
        mesh = meshio.read(mesh_path)
        points = np.asarray(mesh.points, dtype=float)
        row["node_count"] = int(len(points))

        if len(points) > 0:
            dx = points[:, 0].max() - points[:, 0].min()
            dy = points[:, 1].max() - points[:, 1].min()
            dz = points[:, 2].max() - points[:, 2].min()
            row["mesh_bbox_dx"] = float(dx)
            row["mesh_bbox_dy"] = float(dy)
            row["mesh_bbox_dz"] = float(dz)
            row["mesh_bbox_diag"] = float(np.sqrt(dx**2 + dy**2 + dz**2))

        cell_counts = {}
        aspect_quality_parts = []
        tetra_volume_parts = []
        triangle_area_parts = []
        total_elements = 0
        max_dim = 0

        for block in mesh.cells:
            ctype = block.type
            cells = np.asarray(block.data)
            cell_counts[ctype] = cell_counts.get(ctype, 0) + len(cells)
            total_elements += len(cells)

            if ctype in ["tetra", "tetra10"]:
                max_dim = max(max_dim, 3)
                aspect_quality_parts.append(
                    edge_aspect_quality(points, cells[:, :4], [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
                )
                tetra_volume_parts.append(tetra_volumes(points, cells))
            elif ctype in ["triangle", "triangle6"]:
                max_dim = max(max_dim, 2)
                aspect_quality_parts.append(edge_aspect_quality(points, cells[:, :3], [(0, 1), (1, 2), (2, 0)]))
                triangle_area_parts.append(triangle_areas(points, cells))
            elif ctype in ["line", "line3"]:
                max_dim = max(max_dim, 1)

        row["element_count"] = int(total_elements)
        row["mesh_dimension"] = int(max_dim)
        for ctype, count in cell_counts.items():
            row[f"cell_count_{ctype}"] = int(count)

        aspect_quality = np.concatenate(aspect_quality_parts) if aspect_quality_parts else np.array([])
        aspect_quality = aspect_quality[np.isfinite(aspect_quality)]
        aspect_ratio = 1.0 / np.maximum(aspect_quality, 1e-15) if len(aspect_quality) else np.array([])

        row.update(stat_dict("aspect_quality", aspect_quality))
        row.update(stat_dict("aspect_ratio", aspect_ratio))
        row.update(stat_dict("tetra_volume", np.concatenate(tetra_volume_parts) if tetra_volume_parts else []))
        row.update(stat_dict("triangle_area", np.concatenate(triangle_area_parts) if triangle_area_parts else []))

        row["bad_aspect_ratio_count_gt_5"] = int(np.sum(aspect_ratio > 5)) if len(aspect_ratio) else 0
        row["bad_aspect_ratio_count_gt_10"] = int(np.sum(aspect_ratio > 10)) if len(aspect_ratio) else 0
        row["bad_aspect_ratio_ratio_gt_5"] = float(np.mean(aspect_ratio > 5)) if len(aspect_ratio) else np.nan
        row["bad_aspect_ratio_ratio_gt_10"] = float(np.mean(aspect_ratio > 10)) if len(aspect_ratio) else np.nan
        row["mesh_success"] = True

    except Exception as exc:
        row["error"] = str(exc)

    return row


def detection_modes_for_hint(mode_hint: str) -> list[str]:
    text = str(mode_hint).lower()
    modes = ["standard"]
    if "hole" in text or "cylinder" in text:
        modes.append("holes_cylinders")
    if "curvature" in text or "nurbs" in text or "spline" in text:
        modes.append("curvature")
    if "small" in text:
        modes.append("small_features")
    return list(dict.fromkeys(modes))


def make_sweep_rows(row: pd.Series) -> list[dict]:
    mode_hint = row.get("suggested_detection_mode_hint", "standard")
    small_feature = row.get("small_feature_size_estimate", np.nan)
    bbox_diag = row.get("bbox_diag", np.nan)
    rows = []
    for keep_wire_edges in KEEP_WIRE_EDGES_VALUES:
        for tol_rel in SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES:
            for mode in detection_modes_for_hint(mode_hint):
                rows.append(
                    {
                        "file": row["file"],
                        "keepWireEdges": keep_wire_edges,
                        "smallFeatureToleranceRelative": tol_rel,
                        "smallFeatureToleranceAbsPreview": (
                            float(tol_rel * small_feature)
                            if pd.notna(small_feature) and small_feature > 0
                            else np.nan
                        ),
                        "detectionMode": mode,
                        "source_detection_hint": mode_hint,
                        "small_feature_size_estimate": small_feature,
                        "bbox_diag": bbox_diag,
                    }
                )
    return rows


def safe_float(value, default=np.nan) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def safe_bool(value, default=False) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ["true", "1", "yes", "ja", "on"]:
        return True
    if text in ["false", "0", "no", "nein", "off"]:
        return False
    return default


def run_gmsh_sweep() -> pd.DataFrame:
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "libglu1-mesa"], check=False)
    ensure_package("gmsh")
    import gmsh

    step_paths = collect_input_files(
        STEP_INPUT_PATH,
        STEP_INPUT_DIR,
        (".step", ".stp"),
        "Bitte STEP-Dateien oder eine STEP-ZIP hochladen.",
    )
    if not step_paths:
        raise ValueError("Keine STEP-Dateien gefunden.")

    sweep = pd.DataFrame([r for _, row in geom.iterrows() for r in make_sweep_rows(row)])
    sweep.to_csv(OUTPUT_DIR / "mesher_parameter_sweep_plan.csv", index=False)

    step_lookup = {os.path.basename(path): path for path in step_paths}
    sweep_available = sweep[sweep["file"].isin(step_lookup)].copy()
    if RUN_FULL_GMSH_SWEEP:
        sweep_to_run = sweep_available
    else:
        tol_order = {v: i for i, v in enumerate(SMALL_FEATURE_TOLERANCE_RELATIVE_VALUES)}
        sweep_available["tol_priority"] = sweep_available["smallFeatureToleranceRelative"].map(tol_order).fillna(99)
        sweep_available["wire_priority"] = sweep_available["keepWireEdges"].astype(int)
        sweep_available["mode_priority"] = np.where(sweep_available["detectionMode"] == "standard", 0, 1)
        ranked_sweep = (
            sweep_available.sort_values(["file", "tol_priority", "mode_priority", "wire_priority"])
            .copy()
        )
        ranked_sweep["run_rank_per_file"] = ranked_sweep.groupby("file").cumcount()
        ranked_sweep = ranked_sweep[ranked_sweep["run_rank_per_file"] < RUNS_PER_FILE]
        sweep_to_run = (
            ranked_sweep.sort_values(["run_rank_per_file", "file"])
            .head(MAX_GMSH_RUNS)
            .drop(columns=["tol_priority", "wire_priority", "mode_priority", "run_rank_per_file"], errors="ignore")
        )
        if len(sweep_to_run) < len(ranked_sweep):
            print(
                "Hinweis: MAX_GMSH_RUNS begrenzt den Sweep auf "
                f"{len(sweep_to_run)} von {len(ranked_sweep)} priorisierten Laeufen."
            )

    def gmsh_bbox_diag():
        boxes = []
        for dim, tag in gmsh.model.getEntities():
            try:
                boxes.append(gmsh.model.getBoundingBox(dim, tag))
            except Exception:
                pass
        if not boxes:
            return np.nan
        xmin = min(b[0] for b in boxes)
        ymin = min(b[1] for b in boxes)
        zmin = min(b[2] for b in boxes)
        xmax = max(b[3] for b in boxes)
        ymax = max(b[4] for b in boxes)
        zmax = max(b[5] for b in boxes)
        return float(np.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2))

    def gmsh_mode_settings(detection_mode):
        mode = str(detection_mode)
        if mode == "curvature":
            return {"curvature_points": 20, "size_factor": 0.85}
        if mode == "holes_cylinders":
            return {"curvature_points": 16, "size_factor": 0.90}
        if mode == "small_features":
            return {"curvature_points": 20, "size_factor": 0.70}
        return {"curvature_points": 0, "size_factor": 1.10}

    def mesh_step(step_path: str, params: dict, run_id: int) -> dict:
        t0 = time.time()
        base = Path(step_path).stem
        keep_wire_edges = safe_bool(params.get("keepWireEdges"), False)
        tol_rel = safe_float(params.get("smallFeatureToleranceRelative"), 0.0)
        detection_mode = params.get("detectionMode", "standard")
        out_name = (
            f"{base}_run{run_id:05d}_wire{int(keep_wire_edges)}_rtol{tol_rel:.6g}_mode{detection_mode}"
            .replace(".", "p")
            .replace("-", "m")
        )
        out_path = GMSH_OUTPUT_DIR / f"{out_name}.msh"

        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add(base)
            try:
                gmsh.model.occ.importShapes(step_path, highestDimOnly=(not keep_wire_edges))
            except TypeError:
                gmsh.model.occ.importShapes(step_path)
            gmsh.model.occ.synchronize()

            bbox_from_features = safe_float(params.get("bbox_diag"), np.nan)
            small_feature = safe_float(params.get("small_feature_size_estimate"), np.nan)
            bbox_diag = bbox_from_features if pd.notna(bbox_from_features) and bbox_from_features > 0 else gmsh_bbox_diag()
            if pd.isna(small_feature) or small_feature <= 0:
                small_feature = 0.05 * bbox_diag if pd.notna(bbox_diag) and bbox_diag > 0 else 1.0

            settings = gmsh_mode_settings(detection_mode)
            tol_abs = max(tol_rel, 0.0) * small_feature
            mesh_size_min = max(tol_abs, small_feature * 0.03, bbox_diag * 1e-5)
            mesh_size_max = max(small_feature * 2.5 * settings["size_factor"], bbox_diag * 0.04)
            if mesh_size_min > mesh_size_max:
                mesh_size_min = mesh_size_max * 0.25

            gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
            gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", float(settings["curvature_points"]))
            gmsh.option.setNumber("Mesh.Optimize", 1)

            dim = 3 if gmsh.model.getEntities(3) else 2
            gmsh.model.mesh.generate(dim)
            gmsh.write(str(out_path))
            return {
                "mesh_file": str(out_path),
                "gmsh_runtime_sec": time.time() - t0,
                "gmsh_success": True,
                "gmsh_error": "",
                **params,
            }
        except Exception as exc:
            return {
                "mesh_file": "",
                "gmsh_runtime_sec": time.time() - t0,
                "gmsh_success": False,
                "gmsh_error": str(exc),
                **params,
            }
        finally:
            gmsh.finalize()

    run_rows = []
    print("Verfuegbare Sweep-Zeilen:", len(sweep_available))
    print("Ausgefuehrte Gmsh-Laeufe:", len(sweep_to_run))
    print(
        "Dateien mit mindestens einem Lauf:",
        sweep_to_run["file"].nunique() if len(sweep_to_run) else 0,
        "/",
        sweep_available["file"].nunique() if len(sweep_available) else 0,
    )
    for run_id, (_, row) in enumerate(sweep_to_run.iterrows(), start=1):
        print(
            f"[{run_id}/{len(sweep_to_run)}] {row['file']} | "
            f"wire={row['keepWireEdges']} | rtol={row['smallFeatureToleranceRelative']} | "
            f"mode={row['detectionMode']}"
        )
        run_rows.append(mesh_step(step_lookup[row["file"]], row.to_dict(), run_id))

    print("Gmsh-Laeufe abgeschlossen. Analysiere erzeugte Mesh-Dateien...")
    analyzed_rows = []
    for i, run_row in enumerate(run_rows, start=1):
        if i == 1 or i % 50 == 0 or i == len(run_rows):
            print(f"Analysiere Mesh {i}/{len(run_rows)}")
        if run_row["gmsh_success"] and run_row["mesh_file"]:
            analyzed = analyze_msh(run_row["mesh_file"])
            analyzed["runtime_sec"] = run_row["gmsh_runtime_sec"]
            analyzed["error"] = analyzed.get("error", "") or run_row["gmsh_error"]
        else:
            analyzed = {
                "mesh_file": "",
                "mesh_path": "",
                "file": run_row["file"],
                "mesh_success": False,
                "runtime_sec": run_row["gmsh_runtime_sec"],
                "error": run_row["gmsh_error"],
            }
        for col in ["keepWireEdges", "smallFeatureToleranceRelative", "detectionMode"]:
            analyzed[col] = run_row.get(col)
        analyzed_rows.append(analyzed)

    return pd.DataFrame(analyzed_rows)


def score_meshes(mesh_df: pd.DataFrame) -> pd.DataFrame:
    res = mesh_df.copy()
    required_numeric = [
        "element_count",
        "runtime_sec",
        "aspect_quality_p05",
        "aspect_quality_mean",
        "aspect_ratio_p95",
        "bad_aspect_ratio_ratio_gt_5",
        "bad_aspect_ratio_ratio_gt_10",
    ]
    for col in required_numeric:
        if col not in res.columns:
            res[col] = np.nan
    if "mesh_success" not in res.columns:
        res["mesh_success"] = False

    res["mesh_success"] = res["mesh_success"].fillna(False).astype(bool)

    element_ref = max(pd.to_numeric(res["element_count"], errors="coerce").replace(0, np.nan).median(), 1)
    runtime_ref = max(pd.to_numeric(res["runtime_sec"], errors="coerce").replace(0, np.nan).median(), 1e-9)

    res["element_cost_norm"] = pd.to_numeric(res["element_count"], errors="coerce") / element_ref
    res["runtime_cost_norm"] = pd.to_numeric(res["runtime_sec"], errors="coerce") / runtime_ref

    res["mesh_score"] = (
        100.0 * res["mesh_success"].astype(int)
        + 60.0 * pd.to_numeric(res["aspect_quality_p05"], errors="coerce").fillna(0)
        + 25.0 * pd.to_numeric(res["aspect_quality_mean"], errors="coerce").fillna(0)
        - 5.0 * np.log1p(pd.to_numeric(res["aspect_ratio_p95"], errors="coerce").fillna(20))
        - 20.0 * pd.to_numeric(res["bad_aspect_ratio_ratio_gt_5"], errors="coerce").fillna(1.0)
        - 40.0 * pd.to_numeric(res["bad_aspect_ratio_ratio_gt_10"], errors="coerce").fillna(1.0)
        - 2.0 * res["element_cost_norm"].fillna(10)
        - 1.0 * res["runtime_cost_norm"].fillna(0)
    )
    return res


if MESH_SOURCE == "run_gmsh":
    mesh_df = run_gmsh_sweep()
else:
    msh_paths = collect_input_files(
        MSH_INPUT_PATH,
        MESH_INPUT_DIR,
        (".msh",),
        "Bitte `.msh` Dateien oder eine ZIP mit `.msh` Dateien hochladen.",
    )
    if not msh_paths:
        raise ValueError("Keine `.msh` Dateien gefunden.")
    mesh_df = pd.DataFrame([analyze_msh(path) for path in msh_paths])

mesh_df.to_csv(OUTPUT_DIR / "mesh_features_from_msh.csv", index=False)

joined = mesh_df.merge(geom, on="file", how="left", suffixes=("_mesh", "_geom"))
joined.to_csv(OUTPUT_DIR / "msh_joined_with_geometry.csv", index=False)

scored = score_meshes(joined)
scored_export_path = OUTPUT_DIR / "msh_joined_with_geometry_scored.csv"
scored.to_csv(scored_export_path, index=False)

# Haupt-Export fuer den alten Plot-/Regelblock:
# Diese CSV enthaelt Mesh-Parameter, Mesh-Score und Geometriefeatures zusammen.
colab_files.download(str(scored_export_path))

best_per_file = (
    scored.sort_values("mesh_score", ascending=False)
    .groupby("file", as_index=False)
    .head(1)
    .sort_values("file")
)

best_cols = [
    "file",
    "mesh_score",
    "mesh_file",
    "keepWireEdges",
    "smallFeatureToleranceRelative",
    "detectionMode",
    "element_count",
    "aspect_quality_p05",
    "aspect_ratio_p95",
    "bad_aspect_ratio_ratio_gt_5",
    "small_feature_ratio_to_bbox",
    "small_feature_size_estimate",
    "effective_edge_length_p05",
    "face_area_p05",
    "face_aspect_proxy_p95",
    "curved_entity_ratio",
    "circle_radius_min",
    "cylinder_radius_min",
    "bbox_diag",
    "bbox_aspect_ratio",
    "face_count",
    "edge_count",
]
best_export = best_per_file[[c for c in best_cols if c in best_per_file.columns]].rename(
    columns={
        "keepWireEdges": "param_keepWireEdges",
        "smallFeatureToleranceRelative": "param_smallFeatureToleranceRelative",
        "detectionMode": "param_detectionMode",
    }
)
best_export.to_csv(OUTPUT_DIR / "best_parameter_per_file.csv", index=False)

mesh_targets = [
    "mesh_score",
    "element_count",
    "node_count",
    "aspect_quality_min",
    "aspect_quality_p05",
    "aspect_quality_mean",
    "aspect_ratio_p95",
    "aspect_ratio_max",
    "bad_aspect_ratio_ratio_gt_5",
    "bad_aspect_ratio_ratio_gt_10",
    "tetra_volume_p05",
    "triangle_area_p05",
]
mesh_targets = [c for c in mesh_targets if c in scored.columns]

corr_rows = []
for target in mesh_targets:
    y = pd.to_numeric(scored[target], errors="coerce")
    for feature in geometry_features:
        if feature not in scored.columns:
            continue
        x = pd.to_numeric(scored[feature], errors="coerce")
        valid = x.notna() & y.notna()
        if valid.sum() < 5 or x[valid].nunique() <= 1 or y[valid].nunique() <= 1:
            continue
        corr = x[valid].corr(y[valid], method="spearman")
        if pd.notna(corr):
            corr_rows.append(
                {
                    "target": target,
                    "geometry_feature": feature,
                    "spearman_corr": corr,
                    "abs_spearman_corr": abs(corr),
                    "n": int(valid.sum()),
                }
            )

corr_report = pd.DataFrame(corr_rows)
if not corr_report.empty:
    corr_report = corr_report.sort_values(
        ["target", "abs_spearman_corr"], ascending=[True, False]
    )
corr_report.to_csv(OUTPUT_DIR / "geometry_vs_msh_correlations.csv", index=False)

print("Meshes ausgewertet:", len(mesh_df))
print("Erfolgreich:", int(mesh_df["mesh_success"].fillna(False).sum()))
print("Beste Parameter pro Datei:", len(best_per_file))
show(best_export.head(20))


# %% [markdown]
# # Block 3/3 - Parameterregeln aus besten Laeufen ableiten
#
# Ziel:
# - robuste Trennstaerke pro Parameterwert berechnen
# - faire Delta-Effekte gegen Baselines berechnen
# - ML-Feature-Importance pro Parameter erzeugen
# - direkte Regeldatei und Top-Plots exportieren

# %%
ensure_package("scikit-learn", "sklearn")

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

try:
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid")
    PLOTTING_AVAILABLE = True
except Exception:
    PLOTTING_AVAILABLE = False


PARAMETERS = ["keepWireEdges", "smallFeatureToleranceRelative", "detectionMode"]
BASELINES = {
    "keepWireEdges": False,
    "smallFeatureToleranceRelative": 0.0,
    "detectionMode": "standard",
}
BEST_GROUP_RULE_PARAMETERS = ["keepWireEdges", "smallFeatureToleranceRelative"]
RECOMMENDATION_TOP_N = 3
BEST_GAP_EPS = 1.0e-9


def standard_baseline_label() -> str:
    return ", ".join(f"{parameter}={BASELINES[parameter]}" for parameter in PARAMETERS)


def is_standard_parameter_frame(df: pd.DataFrame, prefix: str = "") -> pd.Series:
    keep_wire_col = f"{prefix}keepWireEdges"
    tol_col = f"{prefix}smallFeatureToleranceRelative"
    mode_col = f"{prefix}detectionMode"

    if not {keep_wire_col, tol_col, mode_col}.issubset(df.columns):
        return pd.Series(False, index=df.index)

    return (
        df[keep_wire_col].map(lambda v: safe_bool(v, False)) == BASELINES["keepWireEdges"]
    ) & (
        pd.to_numeric(df[tol_col], errors="coerce") == BASELINES["smallFeatureToleranceRelative"]
    ) & (
        df[mode_col].astype(str) == BASELINES["detectionMode"]
    )


def coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Duplicate Spaltennamen entstehen schnell nach Notebook-Reruns/Merges.

    Pandas gibt bei `df["spalte"]` dann eine DataFrame statt einer Series zurueck.
    Das bricht boolesche Filter in Block 3. Deshalb pro Namen die erste
    nicht-leere Spalte behalten.
    """
    if not df.columns.duplicated().any():
        return df.copy()

    out = pd.DataFrame(index=df.index)
    for col in dict.fromkeys(df.columns):
        same_name = df.loc[:, df.columns == col]
        if same_name.shape[1] == 1:
            out[col] = same_name.iloc[:, 0]
        else:
            out[col] = same_name.bfill(axis=1).iloc[:, 0]
    return out


def normalize_parameter_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = coalesce_duplicate_columns(df)
    rename_map = {
        "param_keepWireEdges": "keepWireEdges",
        "param_smallFeatureToleranceRelative": "smallFeatureToleranceRelative",
        "param_detectionMode": "detectionMode",
    }

    for alias, canonical in rename_map.items():
        if alias not in out.columns:
            continue
        if canonical in out.columns:
            canonical_values = out[canonical]
            alias_values = out[alias]
            missing = canonical_values.isna() | (canonical_values.astype(str).str.strip() == "")
            out.loc[missing, canonical] = alias_values.loc[missing]
            out = out.drop(columns=[alias])
        else:
            out = out.rename(columns={alias: canonical})

    if "mesh_file" in out.columns:
        parsed = out["mesh_file"].fillna("").map(parse_params_from_mesh_name)
        for param in PARAMETERS:
            parsed_values = pd.Series([d.get(param, np.nan) for d in parsed], index=out.index)
            if param not in out.columns:
                out[param] = parsed_values
            else:
                missing = out[param].isna() | (out[param].astype(str).str.strip() == "")
                out.loc[missing, param] = parsed_values.loc[missing]

    if "keepWireEdges" in out.columns:
        out["keepWireEdges"] = out["keepWireEdges"].map(lambda v: safe_bool(v, np.nan))
    if "smallFeatureToleranceRelative" in out.columns:
        out["smallFeatureToleranceRelative"] = pd.to_numeric(out["smallFeatureToleranceRelative"], errors="coerce")
    if "detectionMode" in out.columns:
        out["detectionMode"] = out["detectionMode"].replace({"": np.nan})
        out.loc[out["detectionMode"].notna(), "detectionMode"] = out.loc[
            out["detectionMode"].notna(), "detectionMode"
        ].astype(str)

    return out


def robust_effect_size(values_when_value: pd.Series, values_other: pd.Series, values_all: pd.Series) -> tuple[float, float, float]:
    a = pd.to_numeric(values_when_value, errors="coerce").dropna()
    b = pd.to_numeric(values_other, errors="coerce").dropna()
    all_values = pd.to_numeric(values_all, errors="coerce").dropna()
    if len(a) < MIN_RULE_GROUP_SIZE or len(b) < MIN_RULE_GROUP_SIZE or len(all_values) < 2 * MIN_RULE_GROUP_SIZE:
        return np.nan, np.nan, np.nan
    q1, q3 = all_values.quantile([0.25, 0.75])
    iqr = q3 - q1
    scale = max(abs(float(all_values.median())), abs(float(q1)), abs(float(q3)), 1.0)
    if pd.isna(iqr) or iqr <= scale * RELATIVE_IQR_EPS:
        return np.nan, float(a.median()), float(b.median())
    effect = (a.median() - b.median()) / iqr
    return float(effect), float(a.median()), float(b.median())


def make_best_group_rules(best_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for parameter in BEST_GROUP_RULE_PARAMETERS:
        if parameter not in best_df.columns:
            continue
        for value in sorted(best_df[parameter].dropna().unique(), key=lambda x: str(x)):
            mask = best_df[parameter] == value
            for feature in features:
                if feature not in best_df.columns:
                    continue
                effect, med_value, med_other = robust_effect_size(
                    best_df.loc[mask, feature],
                    best_df.loc[~mask, feature],
                    best_df[feature],
                )
                if pd.isna(effect):
                    continue
                direction = "hoch" if effect > 0 else "niedrig"
                rows.append(
                    {
                        "parameter": parameter,
                        "value": value,
                        "feature": feature,
                        "feature_direction_for_value": direction,
                        "effect_size_robust": effect,
                        "abs_effect_size_robust": abs(effect),
                        "median_when_value_is_best": med_value,
                        "median_other_best_values": med_other,
                        "n_value": int(mask.sum()),
                        "n_other": int((~mask).sum()),
                        "readable_rule": f"Wenn {feature} eher {direction} ist, spricht das fuer {parameter}={value}.",
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["parameter", "value", "abs_effect_size_robust"], ascending=[True, True, False]
    )


def make_ml_importance(best_df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    x_raw = best_df[[f for f in features if f in best_df.columns]].replace([np.inf, -np.inf], np.nan)
    if x_raw.empty:
        return pd.DataFrame()

    count_like = [c for c in x_raw.columns if c.endswith("_count") or c.startswith("entity_") or c.startswith("freecad_")]
    x_raw[count_like] = x_raw[count_like].fillna(0)
    x = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(x_raw), columns=x_raw.columns)

    for parameter in BEST_GROUP_RULE_PARAMETERS:
        if parameter not in best_df.columns:
            continue
        y = best_df[parameter].astype(str)
        if y.nunique() < 2:
            continue
        clf = RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=1,
        )
        clf.fit(x, y)
        pred = clf.predict(x)
        balanced_acc = balanced_accuracy_score(y, pred)
        importances = pd.Series(clf.feature_importances_, index=x.columns).sort_values(ascending=False)
        for feature, importance in importances.items():
            rows.append(
                {
                    "feature": feature,
                    "importance": float(importance),
                    "parameter": parameter,
                    "classes": ", ".join(sorted(y.unique())),
                    "training_balanced_accuracy": float(balanced_acc),
                }
            )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["parameter", "importance"], ascending=[True, False])


def make_fair_delta_effects(all_runs: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    df_runs = normalize_parameter_columns(all_runs)
    needed = {"file", "mesh_score", *PARAMETERS}
    if not needed.issubset(df_runs.columns):
        return pd.DataFrame()

    for parameter in PARAMETERS:
        baseline = BASELINES[parameter]
        values = [v for v in df_runs[parameter].dropna().unique() if str(v) != str(baseline)]
        other_params = [p for p in PARAMETERS if p != parameter and p in df_runs.columns]
        group_cols = ["file"] + other_params

        for value in values:
            baseline_rows = (
                df_runs[df_runs[parameter] == baseline]
                .groupby(group_cols, dropna=False)["mesh_score"]
                .max()
                .reset_index()
                .rename(columns={"mesh_score": "baseline_score"})
            )
            value_rows = (
                df_runs[df_runs[parameter] == value]
                .groupby(group_cols, dropna=False)["mesh_score"]
                .max()
                .reset_index()
                .rename(columns={"mesh_score": "value_score"})
            )
            if baseline_rows.empty or value_rows.empty:
                continue

            pair = baseline_rows.merge(value_rows, on=group_cols, how="inner")
            if len(pair) < 5:
                continue
            pair["delta"] = pair["value_score"] - pair["baseline_score"]

            # Mehrere faire Paare je Datei werden auf Datei-Ebene gemittelt.
            file_delta = (
                pair.groupby("file")["delta"]
                .agg(mean_delta_per_file="mean")
                .reset_index()
                .merge(geom[["file"] + [f for f in features if f in geom.columns]], on="file", how="left")
            )

            y = file_delta["mean_delta_per_file"]
            mean_delta = float(pair["delta"].mean())
            median_delta = float(pair["delta"].median())
            share_better = float((pair["delta"] > 0).mean())

            for feature in features:
                if feature not in file_delta.columns:
                    continue
                x = pd.to_numeric(file_delta[feature], errors="coerce")
                valid = x.notna() & y.notna()
                if valid.sum() < 5 or x[valid].nunique() <= 1 or y[valid].nunique() <= 1:
                    continue
                corr = x[valid].corr(y[valid], method="spearman")
                if pd.isna(corr):
                    continue
                direction = "hoch" if corr > 0 else "niedrig"
                rows.append(
                    {
                        "parameter": parameter,
                        "value": value,
                        "baseline": baseline,
                        "feature": feature,
                        "spearman_corr_with_delta": float(corr),
                        "abs_spearman_corr_with_delta": float(abs(corr)),
                        "feature_direction_for_value": direction,
                        "n_files_with_fair_pair": int(valid.sum()),
                        "mean_delta": mean_delta,
                        "median_delta": median_delta,
                        "share_files_where_value_beats_baseline": share_better,
                        "readable_rule": (
                            f"Wenn {feature} eher {direction} ist, profitiert "
                            f"{parameter}={value} gegen Baseline {baseline} eher."
                        ),
                    }
                )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["parameter", "value", "abs_spearman_corr_with_delta"], ascending=[True, True, False]
    )


def make_direct_rules(best_rules: pd.DataFrame, fair_rules: pd.DataFrame) -> pd.DataFrame:
    parts = []
    if not best_rules.empty:
        a = best_rules.copy()
        a["evidence_type"] = "best_group_signature"
        a["strength"] = a["abs_effect_size_robust"]
        a["mean_delta"] = np.nan
        a["share_files_where_value_beats_baseline"] = np.nan
        parts.append(
            a[
                [
                    "evidence_type",
                    "parameter",
                    "value",
                    "feature",
                    "feature_direction_for_value",
                    "strength",
                    "mean_delta",
                    "share_files_where_value_beats_baseline",
                    "readable_rule",
                ]
            ]
        )

    if not fair_rules.empty:
        b = fair_rules.copy()
        b["evidence_type"] = "delta_vs_baseline"
        b["strength"] = b["abs_spearman_corr_with_delta"]
        parts.append(
            b[
                [
                    "evidence_type",
                    "parameter",
                    "value",
                    "feature",
                    "feature_direction_for_value",
                    "strength",
                    "mean_delta",
                    "share_files_where_value_beats_baseline",
                    "readable_rule",
                ]
            ]
        )

    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(
        ["parameter", "value", "strength"], ascending=[True, True, False]
    )


def make_recommendation_model_table(all_runs: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, list[str]]:
    df = normalize_parameter_columns(all_runs)
    required = {"file", "mesh_score", *PARAMETERS}
    if not required.issubset(df.columns):
        return pd.DataFrame(), []

    model_features = [f for f in features if f in df.columns]
    cols = ["file", "mesh_score", *PARAMETERS, *model_features]
    out = df[cols].copy()
    out["mesh_score"] = pd.to_numeric(out["mesh_score"], errors="coerce")
    out["smallFeatureToleranceRelative"] = pd.to_numeric(
        out["smallFeatureToleranceRelative"], errors="coerce"
    )
    out["keepWireEdges"] = out["keepWireEdges"].map(lambda v: safe_bool(v, np.nan))
    out["detectionMode"] = out["detectionMode"].replace({"": np.nan})
    out = out.dropna(subset=["file", "mesh_score", *PARAMETERS]).reset_index(drop=True)
    file_stats = (
        out.groupby("file", as_index=False)["mesh_score"]
        .agg(
            observed_best_score="max",
            observed_worst_score="min",
            observed_mean_score="mean",
        )
    )
    out = out.merge(file_stats, on="file", how="left")
    out = out.merge(make_standard_baseline_scores(out), on="file", how="left")
    out["delta_vs_standard_baseline"] = out["mesh_score"] - out["standard_baseline_score"]
    out["gap_to_observed_best"] = out["observed_best_score"] - out["mesh_score"]
    out["score_range_per_file"] = out["observed_best_score"] - out["observed_worst_score"]
    out["score_range_per_file"] = out["score_range_per_file"].replace(0, np.nan)
    out["relative_regret_to_best"] = (
        out["gap_to_observed_best"] / out["score_range_per_file"]
    ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    out["relative_lift_vs_standard_baseline"] = (
        out["delta_vs_standard_baseline"] / out["standard_baseline_score"].abs().replace(0, np.nan)
    )
    out["is_observed_best"] = out["gap_to_observed_best"] <= BEST_GAP_EPS
    out["is_better_than_standard"] = out["delta_vs_standard_baseline"] > 0
    out["is_standard_baseline"] = is_standard_parameter_frame(out)
    out = out.dropna(
        subset=["observed_best_score", "standard_baseline_score", "delta_vs_standard_baseline", "gap_to_observed_best"]
    ).reset_index(drop=True)
    return out, model_features


def encode_recommendation_model_frame(
    df: pd.DataFrame,
    model_features: list[str],
    columns: list[str] | None = None,
) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    for feature in model_features:
        if feature in df.columns:
            x[feature] = pd.to_numeric(df[feature], errors="coerce")
        else:
            x[feature] = np.nan

    x["param_keepWireEdges"] = df["keepWireEdges"].map(lambda v: float(safe_bool(v, False)))
    x["param_smallFeatureToleranceRelative"] = pd.to_numeric(
        df["smallFeatureToleranceRelative"], errors="coerce"
    )
    mode_dummies = pd.get_dummies(
        df["detectionMode"].astype(str),
        prefix="param_detectionMode",
        dtype=float,
    )
    x = pd.concat([x, mode_dummies], axis=1)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0.0)
    return x


def make_best_gap_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=500,
        random_state=42,
        min_samples_leaf=2,
        n_jobs=-1,
    )


def make_lift_regressor() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=500,
        random_state=43,
        min_samples_leaf=2,
        n_jobs=-1,
    )


def fit_best_gap_and_lift_regressors(model_df: pd.DataFrame, model_features: list[str]):
    x_raw = encode_recommendation_model_frame(model_df, model_features)
    x_columns = list(x_raw.columns)
    imputer = SimpleImputer(strategy="median")
    x = imputer.fit_transform(x_raw)
    y_gap = pd.to_numeric(model_df["gap_to_observed_best"], errors="coerce")
    y_lift = pd.to_numeric(model_df["delta_vs_standard_baseline"], errors="coerce")
    gap_model = make_best_gap_regressor()
    lift_model = make_lift_regressor()
    gap_model.fit(x, y_gap)
    lift_model.fit(x, y_lift)
    return gap_model, lift_model, imputer, x_columns


def make_standard_baseline_scores(model_df: pd.DataFrame) -> pd.DataFrame:
    baseline_mask = (
        model_df["keepWireEdges"].map(lambda v: safe_bool(v, False)) == BASELINES["keepWireEdges"]
    ) & (
        pd.to_numeric(model_df["smallFeatureToleranceRelative"], errors="coerce")
        == BASELINES["smallFeatureToleranceRelative"]
    ) & (
        model_df["detectionMode"].astype(str) == BASELINES["detectionMode"]
    )
    return (
        model_df.loc[baseline_mask]
        .groupby("file", as_index=False)["mesh_score"]
        .max()
        .rename(columns={"mesh_score": "standard_baseline_score"})
    )


def cross_validate_best_solution_recommendations(model_df: pd.DataFrame, model_features: list[str]):
    files = model_df["file"].astype(str)
    n_files = files.nunique()
    if n_files < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    n_splits = min(5, n_files)
    gkf = GroupKFold(n_splits=n_splits)
    prediction_parts = []

    for fold, (train_idx, test_idx) in enumerate(gkf.split(model_df, groups=files), start=1):
        train_df = model_df.iloc[train_idx].copy()
        test_df = model_df.iloc[test_idx].copy()
        x_train_raw = encode_recommendation_model_frame(train_df, model_features)
        x_columns = list(x_train_raw.columns)
        x_test_raw = encode_recommendation_model_frame(test_df, model_features, columns=x_columns)

        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(x_train_raw)
        x_test = imputer.transform(x_test_raw)

        gap_model = make_best_gap_regressor()
        lift_model = make_lift_regressor()
        gap_model.fit(x_train, train_df["gap_to_observed_best"])
        lift_model.fit(x_train, train_df["delta_vs_standard_baseline"])

        pred = test_df[
            [
                "file",
                *PARAMETERS,
                "mesh_score",
                "standard_baseline_score",
                "observed_best_score",
                "observed_worst_score",
                "score_range_per_file",
                "delta_vs_standard_baseline",
                "relative_lift_vs_standard_baseline",
                "gap_to_observed_best",
                "relative_regret_to_best",
                "is_observed_best",
                "is_better_than_standard",
                "is_standard_baseline",
            ]
        ].copy()
        pred["fold"] = fold
        pred["predicted_gap_to_best"] = gap_model.predict(x_test)
        pred["predicted_relative_regret_to_best"] = (
            pred["predicted_gap_to_best"] / pred["score_range_per_file"]
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        pred["predicted_delta_vs_standard_baseline"] = lift_model.predict(x_test)
        prediction_parts.append(pred)

    cv_predictions = pd.concat(prediction_parts, ignore_index=True)
    cv_predictions["predicted_solution_rank"] = (
        cv_predictions.groupby("file")["predicted_gap_to_best"]
        .rank(method="first", ascending=True)
        .astype(int)
    )
    observed_recommendation = (
        cv_predictions.sort_values(["file", "predicted_gap_to_best"], ascending=[True, True])
        .groupby("file", as_index=False)
        .head(1)
        .rename(
            columns={
                "mesh_score": "recommended_actual_mesh_score",
                "predicted_gap_to_best": "recommended_predicted_gap_to_best",
                "predicted_relative_regret_to_best": "recommended_predicted_relative_regret_to_best",
                "predicted_delta_vs_standard_baseline": "recommended_predicted_delta_vs_standard_baseline",
                "gap_to_observed_best": "recommended_actual_gap_to_best",
                "relative_regret_to_best": "recommended_actual_relative_regret_to_best",
                "delta_vs_standard_baseline": "recommended_actual_delta_vs_standard_baseline",
                "relative_lift_vs_standard_baseline": "recommended_actual_relative_lift_vs_standard_baseline",
                "is_observed_best": "recommended_is_observed_best",
                "is_better_than_standard": "recommended_is_better_than_standard",
                "is_standard_baseline": "recommended_is_standard_baseline",
                "keepWireEdges": "recommended_keepWireEdges",
                "smallFeatureToleranceRelative": "recommended_smallFeatureToleranceRelative",
                "detectionMode": "recommended_detectionMode",
            }
        )
    )
    actual_best = (
        model_df.sort_values(["file", "gap_to_observed_best", "mesh_score"], ascending=[True, True, False])
        .groupby("file", as_index=False)
        .head(1)[["file", *PARAMETERS, "mesh_score"]]
        .rename(
            columns={
                "keepWireEdges": "actual_best_keepWireEdges",
                "smallFeatureToleranceRelative": "actual_best_smallFeatureToleranceRelative",
                "detectionMode": "actual_best_detectionMode",
                "mesh_score": "actual_best_mesh_score",
            }
        )
    )
    top3 = (
        cv_predictions.sort_values(["file", "predicted_gap_to_best"], ascending=[True, True])
        .groupby("file", as_index=False)
        .head(RECOMMENDATION_TOP_N)
        .copy()
    )
    top3_contains = (
        top3.groupby("file")["is_observed_best"]
        .any()
        .reset_index()
        .rename(columns={"is_observed_best": "top3_contains_observed_best"})
    )
    top3_best_score = (
        top3.groupby("file", as_index=False)["mesh_score"]
        .max()
        .rename(columns={"mesh_score": "best_actual_score_inside_top3"})
    )
    top3_contains_better_than_standard = (
        top3.groupby("file")["is_better_than_standard"]
        .any()
        .reset_index()
        .rename(columns={"is_better_than_standard": "top3_contains_solution_better_than_standard"})
    )
    top3_contains_standard = (
        top3.groupby("file")["is_standard_baseline"]
        .any()
        .reset_index()
        .rename(columns={"is_standard_baseline": "top3_contains_standard_baseline"})
    )
    recommendation_eval = (
        observed_recommendation.merge(actual_best, on="file", how="left")
        .merge(top3_contains, on="file", how="left")
        .merge(top3_best_score, on="file", how="left")
        .merge(top3_contains_better_than_standard, on="file", how="left")
        .merge(top3_contains_standard, on="file", how="left")
    )
    recommendation_eval["regret_vs_observed_best"] = (
        recommendation_eval["actual_best_mesh_score"]
        - recommendation_eval["recommended_actual_mesh_score"]
    )
    recommendation_eval["lift_vs_standard_baseline"] = (
        recommendation_eval["recommended_actual_mesh_score"]
        - recommendation_eval["standard_baseline_score"]
    )
    recommendation_eval["top3_oracle_regret_vs_observed_best"] = (
        recommendation_eval["actual_best_mesh_score"]
        - recommendation_eval["best_actual_score_inside_top3"]
    )
    recommendation_eval["top3_oracle_lift_vs_standard_baseline"] = (
        recommendation_eval["best_actual_score_inside_top3"]
        - recommendation_eval["standard_baseline_score"]
    )
    recommendation_eval["matches_observed_best_params"] = (
        recommendation_eval["recommended_keepWireEdges"].astype(str)
        == recommendation_eval["actual_best_keepWireEdges"].astype(str)
    ) & (
        recommendation_eval["recommended_smallFeatureToleranceRelative"].astype(str)
        == recommendation_eval["actual_best_smallFeatureToleranceRelative"].astype(str)
    ) & (
        recommendation_eval["recommended_detectionMode"].astype(str)
        == recommendation_eval["actual_best_detectionMode"].astype(str)
    )

    y_true_gap = cv_predictions["gap_to_observed_best"]
    y_pred_gap = cv_predictions["predicted_gap_to_best"]
    y_true_relative = cv_predictions["relative_regret_to_best"]
    y_pred_relative = cv_predictions["predicted_relative_regret_to_best"]
    y_true_lift = cv_predictions["delta_vs_standard_baseline"]
    y_pred_lift = cv_predictions["predicted_delta_vs_standard_baseline"]
    cv_summary = pd.DataFrame(
        [
            {
                "model": "RandomForestRegressor",
                "target": "gap_to_observed_best_lower_is_better",
                "validation": f"GroupKFold_by_file_{n_splits}",
                "standard_baseline": standard_baseline_label(),
                "rows": int(len(cv_predictions)),
                "files": int(n_files),
                "mae_gap": float(mean_absolute_error(y_true_gap, y_pred_gap)),
                "rmse_gap": float(mean_squared_error(y_true_gap, y_pred_gap) ** 0.5),
                "r2_gap": float(r2_score(y_true_gap, y_pred_gap)) if len(cv_predictions) > 1 else np.nan,
                "mae_relative_regret": float(mean_absolute_error(y_true_relative, y_pred_relative)),
                "rmse_relative_regret": float(mean_squared_error(y_true_relative, y_pred_relative) ** 0.5),
                "r2_relative_regret": float(r2_score(y_true_relative, y_pred_relative))
                if len(cv_predictions) > 1 else np.nan,
                "top1_observed_best_rate": float(recommendation_eval["recommended_is_observed_best"].mean()),
                "top3_contains_observed_best_rate": float(
                    recommendation_eval["top3_contains_observed_best"].fillna(False).mean()
                ),
                "mean_regret_vs_observed_best": float(recommendation_eval["regret_vs_observed_best"].mean()),
                "median_regret_vs_observed_best": float(recommendation_eval["regret_vs_observed_best"].median()),
                "mean_top3_oracle_regret_vs_observed_best": float(
                    recommendation_eval["top3_oracle_regret_vs_observed_best"].mean()
                ),
                "median_top3_oracle_regret_vs_observed_best": float(
                    recommendation_eval["top3_oracle_regret_vs_observed_best"].median()
                ),
                "mean_lift_vs_standard_baseline": float(recommendation_eval["lift_vs_standard_baseline"].mean()),
                "median_lift_vs_standard_baseline": float(recommendation_eval["lift_vs_standard_baseline"].median()),
                "share_recommendation_beats_standard": float(
                    recommendation_eval["recommended_is_better_than_standard"].mean()
                ),
                "share_recommendation_is_standard_baseline": float(
                    recommendation_eval["recommended_is_standard_baseline"].mean()
                ),
                "mean_top3_oracle_lift_vs_standard_baseline": float(
                    recommendation_eval["top3_oracle_lift_vs_standard_baseline"].mean()
                ),
                "share_top3_contains_solution_better_than_standard": float(
                    recommendation_eval["top3_contains_solution_better_than_standard"].fillna(False).mean()
                ),
                "share_top3_contains_standard_baseline": float(
                    recommendation_eval["top3_contains_standard_baseline"].fillna(False).mean()
                ),
                "mae_predicted_lift": float(mean_absolute_error(y_true_lift, y_pred_lift)),
                "rmse_predicted_lift": float(mean_squared_error(y_true_lift, y_pred_lift) ** 0.5),
            }
        ]
    )
    return cv_predictions, cv_summary, recommendation_eval


def make_recommendation_candidates(
    geometry_df: pd.DataFrame,
    model_features: list[str],
) -> pd.DataFrame:
    rows = []
    for _, geom_row in geometry_df.iterrows():
        base = {"file": geom_row["file"]}
        for feature in model_features:
            if feature in geometry_df.columns:
                base[feature] = geom_row.get(feature, np.nan)
        for candidate in make_sweep_rows(geom_row):
            row = dict(base)
            row["keepWireEdges"] = candidate["keepWireEdges"]
            row["smallFeatureToleranceRelative"] = candidate["smallFeatureToleranceRelative"]
            row["detectionMode"] = candidate["detectionMode"]
            row["source_detection_hint"] = candidate.get("source_detection_hint", "")
            rows.append(row)
    return pd.DataFrame(rows)


CV_INTERPRETATION_METRICS = [
    "standard_baseline",
    "rows",
    "files",
    "mae_relative_regret",
    "rmse_relative_regret",
    "r2_relative_regret",
    "top1_observed_best_rate",
    "top3_contains_observed_best_rate",
    "median_regret_vs_observed_best",
    "mean_top3_oracle_regret_vs_observed_best",
    "median_top3_oracle_regret_vs_observed_best",
    "mean_lift_vs_standard_baseline",
    "median_lift_vs_standard_baseline",
    "share_recommendation_beats_standard",
    "share_recommendation_is_standard_baseline",
    "mean_top3_oracle_lift_vs_standard_baseline",
    "share_top3_contains_solution_better_than_standard",
    "share_top3_contains_standard_baseline",
    "mae_predicted_lift",
    "rmse_predicted_lift",
]


def pct_text(value) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{100.0 * float(value):.1f} %"


def signed_lift_interpretation(value, positive: str, negative: str, neutral: str) -> str:
    if pd.isna(value):
        return "nicht auswertbar"
    value = float(value)
    if value > BEST_GAP_EPS:
        return positive
    if value < -BEST_GAP_EPS:
        return negative
    return neutral


def cv_metric_interpretation(metric: str, value) -> str:
    if metric == "standard_baseline":
        return "Vergleichsloesung fuer Lift-Kennzahlen; wenn Top-1 diese Parameter waehlt, ist Lift = 0"
    if metric == "rows":
        return "genuegend Kandidatenlaeufe" if pd.notna(value) and value >= 1000 else "wenige Kandidatenlaeufe"
    if metric == "files":
        return f"{int(value)} unabhaengige STEP-Dateien" if pd.notna(value) else "Anzahl unabhaengiger STEP-Dateien"
    if metric == "mae_relative_regret":
        return "mittlerer Fehler im relativen Ranking-Ziel"
    if metric == "rmse_relative_regret":
        return "Fehler sind teils deutlich"
    if metric == "r2_relative_regret":
        if pd.isna(value):
            return "Modellguete nicht auswertbar"
        if float(value) < 0:
            return "schlechter als eine einfache Mittelwert-Baseline fuer das relative Ziel"
        return f"Modell erklaert ca. {pct_text(value)} der Ranking-Zielvarianz"
    if metric == "top1_observed_best_rate":
        return f"Top-1 trifft in {pct_text(value)} exakt die beobachtete beste Loesung"
    if metric == "top3_contains_observed_best_rate":
        return f"Top-3 enthaelt in {pct_text(value)} die beobachtete beste Loesung"
    if metric == "median_regret_vs_observed_best":
        return "typischer Top-1-Verlust ist sehr klein"
    if metric == "mean_top3_oracle_regret_vs_observed_best":
        return "beste Loesung innerhalb Top-3 verliert im Mittel gegen Optimum"
    if metric == "median_top3_oracle_regret_vs_observed_best":
        return "in typischen Faellen ist Top-3 praktisch am Optimum"
    if metric == "mean_lift_vs_standard_baseline":
        return signed_lift_interpretation(
            value,
            "Top-1 ist im Mittel besser als Standard",
            "Top-1 ist im Mittel schlechter als Standard",
            "Top-1 ist im Mittel etwa gleich gut wie Standard",
        )
    if metric == "median_lift_vs_standard_baseline":
        return signed_lift_interpretation(
            value,
            "typisch besser als Standard",
            "typisch schlechter als Standard",
            "typisch gleich gut wie Standard; haeufig ist die Empfehlung der Standard selbst",
        )
    if metric == "share_recommendation_beats_standard":
        return f"Top-1 schlaegt Standard bei {pct_text(value)} der Dateien"
    if metric == "share_recommendation_is_standard_baseline":
        return f"Top-1 ist bei {pct_text(value)} der Dateien exakt der Standard"
    if metric == "mean_top3_oracle_lift_vs_standard_baseline":
        return signed_lift_interpretation(
            value,
            "beste Top-3-Loesung ist im Mittel besser als Standard",
            "beste Top-3-Loesung ist im Mittel schlechter als Standard",
            "beste Top-3-Loesung ist im Mittel etwa gleich gut wie Standard",
        )
    if metric == "share_top3_contains_solution_better_than_standard":
        return f"Top-3 enthaelt bei {pct_text(value)} eine bessere Loesung als Standard"
    if metric == "share_top3_contains_standard_baseline":
        return f"Top-3 enthaelt bei {pct_text(value)} den Standard als Kandidat"
    if metric == "mae_predicted_lift":
        return "Lift-Vorhersage ist recht ungenau"
    if metric == "rmse_predicted_lift":
        return "groessere Lift-Fehler kommen vor"
    return ""


def make_cv_metric_interpretation_table(cv_summary: pd.DataFrame) -> pd.DataFrame:
    if cv_summary is None or cv_summary.empty:
        return pd.DataFrame(columns=["Kennzahl", "Wert", "Deutung"])

    summary = cv_summary.iloc[0]
    rows = []
    for metric in CV_INTERPRETATION_METRICS:
        if metric not in summary.index:
            continue
        value = summary[metric]
        rows.append(
            {
                "Kennzahl": metric,
                "Wert": value,
                "Deutung": cv_metric_interpretation(metric, value),
            }
        )
    return pd.DataFrame(rows)


def make_ml_parameter_recommendations(
    all_runs: pd.DataFrame,
    geometry_df: pd.DataFrame,
    features: list[str],
    output_dir: Path,
):
    for stale in output_dir.glob("ml_score_model_*.csv"):
        stale.unlink(missing_ok=True)
    for stale_name in [
        "ml_recommendation_eval_by_file.csv",
        "dashboard_ml_predicted_vs_actual.png",
        "dashboard_ml_score_feature_importance.png",
        "dashboard_ml_best_solution_feature_importance.png",
        "dashboard_ml_relative_regret_prediction.png",
    ]:
        (output_dir / stale_name).unlink(missing_ok=True)

    model_df, model_features = make_recommendation_model_table(all_runs, features)
    if model_df.empty or len(model_features) == 0:
        print("ML-Empfehlung uebersprungen: keine gueltigen Trainingsdaten.")
        return {}

    cv_predictions, cv_summary, recommendation_eval = cross_validate_best_solution_recommendations(
        model_df, model_features
    )
    cv_predictions.to_csv(output_dir / "ml_best_solution_cv_predictions.csv", index=False)
    cv_summary.to_csv(output_dir / "ml_best_solution_cv_summary.csv", index=False)
    cv_metric_table = make_cv_metric_interpretation_table(cv_summary)
    cv_metric_table.to_csv(output_dir / "ml_best_solution_cv_metric_table.csv", index=False)
    recommendation_eval.to_csv(output_dir / "ml_best_solution_eval_by_file.csv", index=False)

    gap_model, lift_model, imputer, x_columns = fit_best_gap_and_lift_regressors(model_df, model_features)
    candidates = make_recommendation_candidates(geometry_df, model_features)
    x_candidates_raw = encode_recommendation_model_frame(candidates, model_features, columns=x_columns)
    x_candidates = imputer.transform(x_candidates_raw)
    candidates["predicted_gap_to_best"] = gap_model.predict(x_candidates)
    candidates["predicted_delta_vs_standard_baseline"] = lift_model.predict(x_candidates)
    candidates["recommendation_rank"] = (
        candidates.groupby("file")["predicted_gap_to_best"]
        .rank(method="first", ascending=True)
        .astype(int)
    )
    top_recommendations = candidates[candidates["recommendation_rank"] <= RECOMMENDATION_TOP_N].sort_values(
        ["file", "recommendation_rank"]
    )
    top_recommendations["predicted_gap_to_next_rank"] = (
        top_recommendations.groupby("file")["predicted_gap_to_best"].shift(-1)
        - top_recommendations["predicted_gap_to_best"]
    )
    best_recommendations = top_recommendations[top_recommendations["recommendation_rank"] == 1].copy()
    rank2_margin = (
        top_recommendations[top_recommendations["recommendation_rank"] == 2][["file", "predicted_gap_to_best"]]
        .rename(columns={"predicted_gap_to_best": "rank2_predicted_gap_to_best"})
    )
    best_recommendations = best_recommendations.merge(rank2_margin, on="file", how="left")
    best_recommendations["top1_margin_to_rank2"] = (
        best_recommendations["rank2_predicted_gap_to_best"] - best_recommendations["predicted_gap_to_best"]
    )

    export_cols = [
        "file",
        "recommendation_rank",
        "predicted_gap_to_best",
        "predicted_gap_to_next_rank",
        "top1_margin_to_rank2",
        "predicted_delta_vs_standard_baseline",
        "keepWireEdges",
        "smallFeatureToleranceRelative",
        "detectionMode",
        "source_detection_hint",
    ]
    top_recommendations[[c for c in export_cols if c in top_recommendations.columns]].to_csv(
        output_dir / "ml_parameter_recommendations_top3.csv",
        index=False,
    )
    best_recommendations[[c for c in export_cols if c in best_recommendations.columns]].to_csv(
        output_dir / "ml_parameter_recommendations_best.csv",
        index=False,
    )

    model_input_importances = pd.DataFrame(
        {
            "feature": x_columns,
            "importance": gap_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    model_input_importances["input_type"] = np.where(
        model_input_importances["feature"].astype(str).str.startswith("param_"),
        "candidate_parameter",
        "geometry_feature",
    )
    model_input_importances.to_csv(
        output_dir / "ml_best_solution_model_input_importance_all.csv",
        index=False,
    )

    geometry_importances = model_input_importances[
        model_input_importances["input_type"] == "geometry_feature"
    ].copy()
    geometry_importances.to_csv(output_dir / "ml_best_solution_feature_importance.csv", index=False)

    if not cv_summary.empty:
        print("ML-Bestloesungsmodell:")
        show(cv_summary)
    print("Top-3 ML-Parameterempfehlungen exportiert:", output_dir / "ml_parameter_recommendations_top3.csv")

    return {
        "model_df": model_df,
        "cv_predictions": cv_predictions,
        "cv_summary": cv_summary,
        "cv_metric_table": cv_metric_table,
        "recommendation_eval": recommendation_eval,
        "top_recommendations": top_recommendations,
        "best_recommendations": best_recommendations,
        "feature_importance": geometry_importances,
        "model_input_importance_all": model_input_importances,
    }


def plot_top_rules(rule_df: pd.DataFrame, top_n: int = 25):
    if not PLOTTING_AVAILABLE or rule_df.empty:
        return
    if "strength" in rule_df.columns:
        strength_col = "strength"
        xlabel = "Regelstaerke"
        title_prefix = "Top-Regeln fuer Parameter"
    elif "abs_effect_size_robust" in rule_df.columns:
        strength_col = "abs_effect_size_robust"
        xlabel = "Trennstaerke"
        title_prefix = "Top-Koerperfeatures fuer optimalen Parameter"
    else:
        return

    plot_df = rule_df.copy()
    plot_df[strength_col] = pd.to_numeric(plot_df[strength_col], errors="coerce")
    plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(subset=[strength_col])
    if plot_df.empty:
        return

    for parameter in plot_df["parameter"].dropna().unique():
        tmp = plot_df[plot_df["parameter"] == parameter].nlargest(top_n, strength_col).copy()
        if tmp.empty:
            continue
        if "evidence_type" in tmp.columns:
            tmp["legend_value"] = tmp["value"].astype(str) + " | " + tmp["evidence_type"].astype(str)
            hue_col = "legend_value"
        else:
            hue_col = "value"
        plt.figure(figsize=(10, max(5, 0.35 * len(tmp))))
        sns.barplot(
            data=tmp,
            x=strength_col,
            y="feature",
            hue=hue_col,
            dodge=False,
        )
        plt.xlabel(xlabel)
        plt.ylabel("")
        plt.title(f"{title_prefix}: {parameter}")
        plt.tight_layout()
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", str(parameter))
        plt.savefig(OUTPUT_DIR / f"top_features_for_{safe}.png", dpi=180, bbox_inches="tight")
        plt.show()


def display_table_preview(
    title: str,
    df: pd.DataFrame | None,
    max_rows: int = 20,
    columns: list[str] | None = None,
) -> None:
    if df is None or df.empty:
        return
    if columns is not None:
        available = [c for c in columns if c in df.columns]
        if not available:
            return
        view = df[available].copy()
    else:
        view = df.copy()
    print(f"\n{title} ({len(df)} Zeilen, {len(df.columns)} Spalten)")
    show(view.head(max_rows))


def save_and_show_plot(output_dir: Path, file_name: str) -> None:
    plt.tight_layout()
    plt.savefig(output_dir / file_name, dpi=180, bbox_inches="tight")
    plt.show()


def plot_parameter_count_summary(
    df: pd.DataFrame,
    column_map: dict[str, str],
    title: str,
    output_dir: Path,
    file_name: str,
) -> None:
    available = [(label, col) for label, col in column_map.items() if col in df.columns]
    if not PLOTTING_AVAILABLE or df.empty or not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(4.3 * len(available), 4))
    if len(available) == 1:
        axes = [axes]
    for ax, (label, col) in zip(axes, available):
        plot_df = df.copy()
        plot_df[col] = plot_df[col].astype(str)
        order = plot_df[col].value_counts().index.tolist()
        sns.countplot(data=plot_df, x=col, order=order, ax=ax)
        ax.set_title(label)
        ax.set_xlabel("")
        ax.set_ylabel("Anzahl Dateien")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle(title)
    save_and_show_plot(output_dir, file_name)


def display_csv_output_dashboard(
    output_dir: Path,
    direct_rules_df: pd.DataFrame | None = None,
    ml_outputs: dict | None = None,
) -> None:
    print("\n# Direkte CSV-Output-Uebersicht")

    csv_tables: dict[str, pd.DataFrame] = {}
    overview_rows = []
    for path in sorted(output_dir.glob("*.csv")):
        try:
            table = pd.read_csv(path)
            csv_tables[path.name] = table
            overview_rows.append(
                {
                    "csv": path.name,
                    "rows": len(table),
                    "columns": len(table.columns),
                    "erste_spalten": ", ".join(map(str, table.columns[:8])),
                }
            )
        except Exception as exc:
            overview_rows.append(
                {
                    "csv": path.name,
                    "rows": np.nan,
                    "columns": np.nan,
                    "erste_spalten": f"Lesefehler: {exc}",
                }
            )

    if overview_rows:
        show(pd.DataFrame(overview_rows))

    if ml_outputs:
        csv_tables.setdefault("ml_best_solution_cv_summary.csv", ml_outputs.get("cv_summary", pd.DataFrame()))
        csv_tables.setdefault("ml_best_solution_cv_metric_table.csv", ml_outputs.get("cv_metric_table", pd.DataFrame()))
        csv_tables.setdefault("ml_best_solution_eval_by_file.csv", ml_outputs.get("recommendation_eval", pd.DataFrame()))
        csv_tables.setdefault("ml_parameter_recommendations_top3.csv", ml_outputs.get("top_recommendations", pd.DataFrame()))
        csv_tables.setdefault("ml_parameter_recommendations_best.csv", ml_outputs.get("best_recommendations", pd.DataFrame()))
        csv_tables.setdefault("ml_best_solution_feature_importance.csv", ml_outputs.get("feature_importance", pd.DataFrame()))
        csv_tables.setdefault(
            "ml_best_solution_model_input_importance_all.csv",
            ml_outputs.get("model_input_importance_all", pd.DataFrame()),
        )
    if direct_rules_df is not None:
        csv_tables.setdefault("DIRECT_feature_to_parameter_rules_FIXED.csv", direct_rules_df)

    display_table_preview(
        "ML-Auswertung: Kennzahlen",
        csv_tables.get("ml_best_solution_cv_metric_table.csv"),
        max_rows=30,
        columns=[
            "Kennzahl",
            "Wert",
            "Deutung",
        ],
    )
    display_table_preview(
        "ML-Bestloesungsmodell: Validierung",
        csv_tables.get("ml_best_solution_cv_summary.csv"),
        columns=[
            "model",
            "target",
            "validation",
            "standard_baseline",
            "rows",
            "files",
            "mae_gap",
            "rmse_gap",
            "r2_gap",
            "mae_relative_regret",
            "rmse_relative_regret",
            "r2_relative_regret",
            "top1_observed_best_rate",
            "top3_contains_observed_best_rate",
            "mean_regret_vs_observed_best",
            "median_regret_vs_observed_best",
            "mean_top3_oracle_regret_vs_observed_best",
            "median_top3_oracle_regret_vs_observed_best",
            "mean_lift_vs_standard_baseline",
            "median_lift_vs_standard_baseline",
            "share_recommendation_beats_standard",
            "share_recommendation_is_standard_baseline",
            "mean_top3_oracle_lift_vs_standard_baseline",
            "share_top3_contains_solution_better_than_standard",
            "share_top3_contains_standard_baseline",
            "mae_predicted_lift",
            "rmse_predicted_lift",
        ],
    )
    display_table_preview(
        "ML-Empfehlung Top 1 pro STEP-Datei",
        csv_tables.get("ml_parameter_recommendations_best.csv"),
        columns=[
            "file",
            "recommendation_rank",
            "predicted_gap_to_best",
            "top1_margin_to_rank2",
            "predicted_delta_vs_standard_baseline",
            "keepWireEdges",
            "smallFeatureToleranceRelative",
            "detectionMode",
            "source_detection_hint",
        ],
    )
    display_table_preview(
        "ML-Empfehlung Top 3 pro STEP-Datei",
        csv_tables.get("ml_parameter_recommendations_top3.csv"),
        max_rows=30,
        columns=[
            "file",
            "recommendation_rank",
            "predicted_gap_to_best",
            "predicted_gap_to_next_rank",
            "predicted_delta_vs_standard_baseline",
            "keepWireEdges",
            "smallFeatureToleranceRelative",
            "detectionMode",
            "source_detection_hint",
        ],
    )
    display_table_preview(
        "Beobachtet beste getestete Parameter",
        csv_tables.get("best_parameter_per_file.csv"),
        columns=[
            "file",
            "mesh_score",
            "param_keepWireEdges",
            "param_smallFeatureToleranceRelative",
            "param_detectionMode",
            "element_count",
            "aspect_quality_p05",
            "aspect_ratio_p95",
            "bad_aspect_ratio_ratio_gt_5",
        ],
    )
    display_table_preview(
        "Empfehlungsqualitaet je Datei",
        csv_tables.get("ml_best_solution_eval_by_file.csv"),
        columns=[
            "file",
            "recommended_actual_mesh_score",
            "recommended_predicted_gap_to_best",
            "recommended_predicted_delta_vs_standard_baseline",
            "recommended_actual_gap_to_best",
            "recommended_actual_relative_regret_to_best",
            "actual_best_mesh_score",
            "standard_baseline_score",
            "regret_vs_observed_best",
            "top3_oracle_regret_vs_observed_best",
            "lift_vs_standard_baseline",
            "top3_oracle_lift_vs_standard_baseline",
            "recommended_is_observed_best",
            "top3_contains_observed_best",
            "recommended_is_better_than_standard",
            "top3_contains_solution_better_than_standard",
            "recommended_is_standard_baseline",
            "top3_contains_standard_baseline",
            "matches_observed_best_params",
        ],
    )
    display_table_preview(
        "Direkte Regeln: Feature zu Parameter",
        csv_tables.get("DIRECT_feature_to_parameter_rules_FIXED.csv"),
        columns=[
            "evidence_type",
            "parameter",
            "value",
            "feature",
            "feature_direction_for_value",
            "strength",
            "mean_delta",
            "share_files_where_value_beats_baseline",
            "readable_rule",
        ],
    )

    if not PLOTTING_AVAILABLE:
        print("Plots uebersprungen: matplotlib/seaborn nicht verfuegbar.")
        return

    cv_predictions = csv_tables.get("ml_best_solution_cv_predictions.csv", pd.DataFrame())
    if {"gap_to_observed_best", "predicted_gap_to_best"}.issubset(cv_predictions.columns):
        plot_df = cv_predictions.copy()
        plot_df["gap_to_observed_best"] = pd.to_numeric(plot_df["gap_to_observed_best"], errors="coerce")
        plot_df["predicted_gap_to_best"] = pd.to_numeric(plot_df["predicted_gap_to_best"], errors="coerce")
        plot_df = plot_df.dropna(subset=["gap_to_observed_best", "predicted_gap_to_best"])
        if not plot_df.empty:
            plt.figure(figsize=(6, 5))
            hue_col = "detectionMode" if "detectionMode" in plot_df.columns else None
            sns.scatterplot(
                data=plot_df,
                x="gap_to_observed_best",
                y="predicted_gap_to_best",
                hue=hue_col,
                alpha=0.75,
            )
            lo = float(min(plot_df["gap_to_observed_best"].min(), plot_df["predicted_gap_to_best"].min()))
            hi = float(max(plot_df["gap_to_observed_best"].max(), plot_df["predicted_gap_to_best"].max()))
            plt.plot([lo, hi], [lo, hi], color="black", linestyle="--", linewidth=1)
            plt.xlabel("Echter Abstand zur besten Loesung")
            plt.ylabel("Vorhergesagter Abstand zur besten Loesung")
            plt.title("ML-Diagnose: vorhergesagter Abstand zur besten Loesung")
            save_and_show_plot(output_dir, "dashboard_ml_gap_prediction.png")

    recommendation_eval = csv_tables.get("ml_best_solution_eval_by_file.csv", pd.DataFrame())
    if {"regret_vs_observed_best", "lift_vs_standard_baseline"}.issubset(recommendation_eval.columns):
        plot_df = recommendation_eval.copy()
        for col in ["regret_vs_observed_best", "lift_vs_standard_baseline"]:
            plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        sns.histplot(plot_df["regret_vs_observed_best"].dropna(), bins=15, ax=axes[0])
        axes[0].set_title("Abstand zur besten getesteten Loesung")
        axes[0].set_xlabel("Score-Verlust")
        axes[0].set_ylabel("Anzahl Dateien")
        sns.histplot(plot_df["lift_vs_standard_baseline"].dropna(), bins=15, ax=axes[1])
        axes[1].set_title("Gewinn gegenueber Standard-Baseline")
        axes[1].set_xlabel("Score-Gewinn")
        axes[1].set_ylabel("Anzahl Dateien")
        save_and_show_plot(output_dir, "dashboard_ml_recommendation_quality.png")

    plot_parameter_count_summary(
        csv_tables.get("ml_parameter_recommendations_best.csv", pd.DataFrame()),
        {
            "keepWireEdges": "keepWireEdges",
            "smallFeatureToleranceRelative": "smallFeatureToleranceRelative",
            "detectionMode": "detectionMode",
        },
        "ML Top-1 Empfehlungen: Parameterverteilung",
        output_dir,
        "dashboard_ml_recommended_parameter_counts.png",
    )
    plot_parameter_count_summary(
        csv_tables.get("best_parameter_per_file.csv", pd.DataFrame()),
        {
            "keepWireEdges": "param_keepWireEdges",
            "smallFeatureToleranceRelative": "param_smallFeatureToleranceRelative",
            "detectionMode": "param_detectionMode",
        },
        "Beste getestete Parameter: Verteilung",
        output_dir,
        "dashboard_observed_best_parameter_counts.png",
    )

    feature_importance = csv_tables.get("ml_best_solution_feature_importance.csv", pd.DataFrame())
    if {"feature", "importance"}.issubset(feature_importance.columns):
        plot_df = feature_importance.copy()
        plot_df["importance"] = pd.to_numeric(plot_df["importance"], errors="coerce")
        plot_df = plot_df.dropna(subset=["importance"]).nlargest(25, "importance")
        if not plot_df.empty:
            plt.figure(figsize=(10, max(5, 0.32 * len(plot_df))))
            sns.barplot(data=plot_df, x="importance", y="feature")
            plt.xlabel("Importance")
            plt.ylabel("")
            plt.title("ML-Bestloesungsmodell: wichtigste Geometrie-Eingaben")
            save_and_show_plot(output_dir, "dashboard_ml_best_solution_feature_importance.png")


best_for_rules = normalize_parameter_columns(best_per_file)
all_runs_for_rules = normalize_parameter_columns(scored)

best_rules = make_best_group_rules(best_for_rules, geometry_features)
best_rules.to_csv(OUTPUT_DIR / "feature_rules_from_best_parameters.csv", index=False)

ml_importance = make_ml_importance(best_for_rules, geometry_features)
ml_importance.to_csv(OUTPUT_DIR / "ml_feature_importance_for_best_parameters.csv", index=False)

fair_rules = make_fair_delta_effects(all_runs_for_rules, geometry_features)
fair_rules.to_csv(OUTPUT_DIR / "fair_parameter_delta_feature_effects.csv", index=False)

direct_rules = make_direct_rules(best_rules, fair_rules)
direct_rules.to_csv(OUTPUT_DIR / "DIRECT_feature_to_parameter_rules_FIXED.csv", index=False)

ml_recommendation_outputs = make_ml_parameter_recommendations(scored, geom, geometry_features, OUTPUT_DIR)

plot_top_rules(direct_rules)
display_csv_output_dashboard(OUTPUT_DIR, direct_rules, ml_recommendation_outputs)

zip_path = Path("functional_step_outputs.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in OUTPUT_DIR.rglob("*"):
        if path.is_file():
            zf.write(path, arcname=path.relative_to(OUTPUT_DIR))

print("Regeln und ML-Empfehlungen exportiert:")
print("- feature_rules_from_best_parameters.csv")
print("- ml_feature_importance_for_best_parameters.csv")
print("- fair_parameter_delta_feature_effects.csv")
print("- DIRECT_feature_to_parameter_rules_FIXED.csv")
print("- ml_best_solution_cv_summary.csv")
print("- ml_best_solution_cv_metric_table.csv")
print("- ml_best_solution_eval_by_file.csv")
print("- ml_parameter_recommendations_best.csv")
print("- ml_parameter_recommendations_top3.csv")
print("- ml_best_solution_feature_importance.csv (nur Geometrie-Eingaben)")
print("- ml_best_solution_model_input_importance_all.csv (Diagnose inkl. Parameter)")
print("- dashboard_*.png")
print("ZIP:", zip_path)

show(direct_rules.head(40))

colab_files.download(str(zip_path))
