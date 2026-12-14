# Fixed Dr.Q / RESS mesh batch script for directly uploaded STEP/STP files.
#
# Expected layout in Dr.Q:
#   assets/
#     part_001.step
#     part_002.stp
#     ...
#
# If no assets/ folder exists, the script falls back to the current working
# directory and searches recursively for .step/.stp files.

import csv
import os
import time
from itertools import product
from os.path import join

import numpy as np
from ress import *
from unitforge import *


# ------------------------------------------------------------
# Start log
# ------------------------------------------------------------

log_message(f"Running RESS version {version()}")


# ------------------------------------------------------------
# Folders
# ------------------------------------------------------------

assets_dir = os.environ.get("DRQ_ASSETS_DIR", "assets")
results_dir = os.environ.get("DRQ_RESULTS_DIR", "results")
geometry_dir = os.environ.get("DRQ_GEOMETRY_DIR", assets_dir)

os.makedirs(results_dir, exist_ok=True)


def find_step_files(root_dir):
    """Find .step/.stp files recursively below root_dir."""
    geometry_files = []
    if not os.path.isdir(root_dir):
        return geometry_files

    for root, _dirs, files in os.walk(root_dir):
        for file_name in files:
            if file_name.lower().endswith((".step", ".stp")):
                geometry_files.append(join(root, file_name))
    return sorted(geometry_files)


geometry_paths = find_step_files(geometry_dir)

# Useful in Dr.Q if files were uploaded next to the script instead of assets/.
if not geometry_paths and geometry_dir != ".":
    fallback_geometry_paths = find_step_files(".")
    if fallback_geometry_paths:
        geometry_dir = "."
        geometry_paths = fallback_geometry_paths

log_message(f"Geometry directory: {geometry_dir}")
log_message(f"Found {len(geometry_paths)} geometry files")

if len(geometry_paths) == 0:
    raise RuntimeError(
        f"No .step or .stp files found. Checked '{geometry_dir}'"
    )


# ------------------------------------------------------------
# Material
# ------------------------------------------------------------

density_B3 = Density.iron()
youngs_modulus_B3 = Stress(210000.0, StressUnit.MPa)
poisson_ratio_B3 = 0.3

material_B3 = LinearIsotropic(
    e=youngs_modulus_B3,
    nu=poisson_ratio_B3,
    rho=density_B3,
)

materials = {1: material_B3}


# ------------------------------------------------------------
# Parameter combinations
# ------------------------------------------------------------

size_factors = [0.5, 1.0, 2.0]

# RESS 0.3.14 reports "Expected unitforge.Angle, got builtins.float" when a
# plain float is passed as the first AutomaticRefinementSettings argument.
# Therefore we vary maximum_refinement again, but use a fixed Angle for the
# refinement criterion. If Dr.Q/RESS still rejects the settings object, the
# single run automatically falls back to meshing without refinement.
automatic_refinement_enabled = True
refinement_angle_degrees = 20.0
maximum_refinements = [5, 10, 20]

# target_quality is intentionally unused while the RESS API expects an Angle.
# The CSV column is kept for compatibility with older result files.
target_qualities = [""]

parameter_combinations = list(
    product(size_factors, target_qualities, maximum_refinements)
)

excluded_geometry_names = {
    "B6599.step",
    "B6600.step",
    "B6601.step",
    "B6602.step",
    "B6603.step",
    "B6604.step",
}

log_message(f"Parameter combinations per geometry: {len(parameter_combinations)}")
if automatic_refinement_enabled:
    log_message(
        "Automatic refinement requested with fixed angle "
        f"{refinement_angle_degrees} degrees; varying maximum_refinement"
    )
else:
    log_message("Automatic refinement disabled; varying only size_factor")
if excluded_geometry_names:
    log_message(
        "Excluded geometries from mesh pool: "
        f"{', '.join(sorted(excluded_geometry_names))}"
    )
log_message(
    "Total planned mesh runs before geometry filtering: "
    f"{len(geometry_paths) * len(parameter_combinations)}"
)


# ------------------------------------------------------------
# CSV setup
# ------------------------------------------------------------

csv_path = join(results_dir, "mesh_quality_summary.csv")
geometry_screening_csv_path = join(results_dir, "geometry_screening_summary.csv")

fieldnames = [
    "geometry",
    "geometry_path",
    "geometry_type",
    "geometry_screening_status",
    "geometry_screening_reason",
    "size_factor",
    "target_quality",
    "maximum_refinement",
    "refinement_angle_degrees",
    "automatic_refinement_status",
    "min_quality",
    "avg_quality",
    "num_elements",
    "num_nodes",
    "runtime_seconds",
    "status",
    "error",
]

screening_fieldnames = [
    "geometry",
    "geometry_path",
    "geometry_type",
    "is_supported_for_meshing",
    "reason",
]

mesh_quality_summary = []
geometry_screening_summary = []


def write_csv(path, rows, csv_fieldnames):
    """Write rows to CSV, overwriting the file with the current state."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------
# STEP screening helpers
# ------------------------------------------------------------

def read_step_text_lower(path):
    """Read a STEP/STP file as lowercase text for heuristic screening only."""
    encodings = ["utf-8", "latin-1", "cp1252"]

    for encoding in encodings:
        try:
            with open(path, "r", encoding=encoding, errors="ignore") as handle:
                return handle.read().lower()
        except Exception:
            pass

    raise RuntimeError(f"Could not read STEP file as text: {path}")


def screen_step_geometry(path):
    """Conservative text heuristic to skip likely shell/surface-only files."""
    try:
        text = read_step_text_lower(path)
    except Exception as exc:
        return {
            "geometry_type": "unknown",
            "is_supported_for_meshing": False,
            "reason": f"could_not_read_step_file: {exc}",
        }

    has_manifold_solid_brep = "manifold_solid_brep" in text
    has_brep_with_voids = "brep_with_voids" in text
    has_solid_model = "solid_model" in text
    has_closed_shell = "closed_shell" in text

    has_open_shell = "open_shell" in text
    has_shell_based_surface_model = "shell_based_surface_model" in text
    has_face_based_surface_model = "face_based_surface_model" in text
    has_geometric_set = "geometric_set" in text
    has_surface_model = "surface_model" in text

    if has_manifold_solid_brep or has_brep_with_voids:
        return {
            "geometry_type": "solid",
            "is_supported_for_meshing": True,
            "reason": "solid entity detected: MANIFOLD_SOLID_BREP or BREP_WITH_VOIDS",
        }

    if has_solid_model and has_closed_shell:
        return {
            "geometry_type": "likely_solid",
            "is_supported_for_meshing": True,
            "reason": "SOLID_MODEL and CLOSED_SHELL detected",
        }

    if has_shell_based_surface_model or has_face_based_surface_model or has_open_shell:
        return {
            "geometry_type": "shell_or_surface_only",
            "is_supported_for_meshing": False,
            "reason": (
                "shell/surface entity detected: OPEN_SHELL, "
                "SHELL_BASED_SURFACE_MODEL, or FACE_BASED_SURFACE_MODEL"
            ),
        }

    if has_closed_shell and not has_manifold_solid_brep and not has_brep_with_voids:
        return {
            "geometry_type": "closed_shell_without_solid_brep",
            "is_supported_for_meshing": False,
            "reason": (
                "CLOSED_SHELL detected but no MANIFOLD_SOLID_BREP/BREP_WITH_VOIDS; "
                "skipped to avoid shell-only crash"
            ),
        }

    if has_surface_model or has_geometric_set:
        return {
            "geometry_type": "surface_or_geometric_set",
            "is_supported_for_meshing": False,
            "reason": "surface/geometric set detected; likely not a volume solid",
        }

    return {
        "geometry_type": "unknown",
        "is_supported_for_meshing": False,
        "reason": "could not detect a supported solid STEP representation",
    }


# ------------------------------------------------------------
# Mesh result helpers
# ------------------------------------------------------------

def finite_numeric_array(value):
    """Convert a value to a flat finite float array, or return an empty array."""
    if callable(value):
        value = value()

    if hasattr(value, "values") and not isinstance(value, np.ndarray):
        try:
            value = value.values
        except Exception:
            pass

    try:
        arr = np.array(value, dtype=float).flatten()
    except Exception:
        return np.array([], dtype=float)

    return arr[np.isfinite(arr)]


def read_numeric_attr(obj, attr_names):
    """Read a numeric attribute or zero-argument method from an object."""
    for attr_name in attr_names:
        if not hasattr(obj, attr_name):
            continue
        try:
            value = getattr(obj, attr_name)
            if callable(value):
                value = value()
            return float(value)
        except Exception:
            pass
    return None


def extract_mesh_quality(mesh):
    """Extract min_quality and avg_quality from common RESS mesh.quality shapes."""
    if not hasattr(mesh, "quality"):
        raise RuntimeError("Mesh object has no 'quality' attribute")

    quality_info = mesh.quality
    if callable(quality_info):
        quality_info = quality_info()

    if isinstance(quality_info, dict):
        preferred_keys = [
            "quality",
            "element_quality",
            "element_qualities",
            "scaled_jacobian",
            "jacobian",
        ]
        ordered_keys = [
            key for key in preferred_keys if key in quality_info
        ] + [
            key for key in quality_info.keys() if key not in preferred_keys
        ]

        for key in ordered_keys:
            arr = finite_numeric_array(quality_info[key])
            if arr.size > 0:
                return float(np.min(arr)), float(np.mean(arr))

        raise RuntimeError(
            f"Could not extract numeric quality values from mesh.quality dict: {quality_info}"
        )

    min_value = read_numeric_attr(
        quality_info,
        ["min", "minimum", "min_quality", "quality_min"],
    )
    mean_value = read_numeric_attr(
        quality_info,
        ["mean", "avg", "average", "avg_quality", "quality_mean"],
    )
    if min_value is not None and mean_value is not None:
        return float(min_value), float(mean_value)

    for attr_name in [
        "values",
        "quality",
        "qualities",
        "element_quality",
        "element_qualities",
    ]:
        if hasattr(quality_info, attr_name):
            try:
                arr = finite_numeric_array(getattr(quality_info, attr_name))
                if arr.size > 0:
                    return float(np.min(arr)), float(np.mean(arr))
            except Exception:
                pass

    arr = finite_numeric_array(quality_info)
    if arr.size > 0:
        return float(np.min(arr)), float(np.mean(arr))

    raise RuntimeError(
        f"Could not extract numeric quality values from mesh.quality: {quality_info}"
    )


def get_optional_mesh_value(mesh, possible_names):
    """Read optional element/node counts from different possible RESS APIs."""
    for name in possible_names:
        if not hasattr(mesh, name):
            continue
        try:
            value = getattr(mesh, name)
            if callable(value):
                value = value()
            try:
                return int(value)
            except Exception:
                return int(len(value))
        except Exception:
            pass
    return ""


def make_angle_degrees(degrees):
    """Construct a unitforge.Angle in degrees across likely unitforge APIs."""
    angle_class = globals().get("Angle")
    if angle_class is None:
        raise RuntimeError("unitforge.Angle is not available")

    errors = []
    angle_unit_class = globals().get("AngleUnit")

    if angle_unit_class is not None:
        for unit_name in [
            "deg",
            "degree",
            "degrees",
            "Deg",
            "Degree",
            "Degrees",
            "DEG",
            "DEGREE",
            "DEGREES",
        ]:
            if hasattr(angle_unit_class, unit_name):
                unit = getattr(angle_unit_class, unit_name)
                try:
                    return angle_class(float(degrees), unit)
                except Exception as exc:
                    errors.append(f"Angle({degrees}, AngleUnit.{unit_name}): {exc}")

    for method_name in [
        "deg",
        "degree",
        "degrees",
        "from_deg",
        "from_degree",
        "from_degrees",
    ]:
        if hasattr(angle_class, method_name):
            method = getattr(angle_class, method_name)
            try:
                return method(float(degrees))
            except Exception as exc:
                errors.append(f"Angle.{method_name}({degrees}): {exc}")

    try:
        return angle_class(float(degrees))
    except Exception as exc:
        errors.append(f"Angle({degrees}): {exc}")

    raise RuntimeError(
        "Could not construct unitforge.Angle in degrees. Tried: "
        + " | ".join(errors)
    )


def refinement_error_looks_like_api_mismatch(exc):
    """Return True for errors that likely come from wrong refinement API types."""
    text = str(exc).lower()
    return any(
        marker in text
        for marker in [
            "angle",
            "unitforge",
            "automaticrefinementsettings",
            "expected",
            "argument",
            "type",
        ]
    )


def build_automatic_refinement_settings(maximum_refinement):
    """Build AutomaticRefinementSettings or return a fallback status."""
    if not automatic_refinement_enabled:
        return None, "disabled"

    try:
        angle = make_angle_degrees(refinement_angle_degrees)
        settings = AutomaticRefinementSettings(
            angle,
            int(maximum_refinement),
        )
        return settings, "enabled"
    except Exception as exc:
        log_message(
            "Automatic refinement settings unavailable; falling back without "
            f"refinement for this run. error={exc}"
        )
        return None, f"fallback_settings_error: {exc}"


def generate_mesh_safely(geometry_file_path, materials, size_factor, maximum_refinement):
    """Generate mesh, retrying without refinement only for refinement API errors."""
    settings, refinement_status = build_automatic_refinement_settings(maximum_refinement)

    if settings is None:
        mesh = Mesh.generate_from_geometry(
            geometry_file_path,
            materials,
            size_factor=size_factor,
            order=ElemOrder.Linear,
        )
        return mesh, refinement_status

    try:
        mesh = Mesh.generate_from_geometry(
            geometry_file_path,
            materials,
            size_factor=size_factor,
            order=ElemOrder.Linear,
            automatic_refinement_settings=settings,
        )
        return mesh, refinement_status
    except KeyboardInterrupt:
        raise
    except SystemExit:
        raise
    except BaseException as exc:
        if not refinement_error_looks_like_api_mismatch(exc):
            raise

        log_message(
            "Automatic refinement call failed with an API/type error; retrying "
            f"without refinement for this run. error={exc}"
        )
        mesh = Mesh.generate_from_geometry(
            geometry_file_path,
            materials,
            size_factor=size_factor,
            order=ElemOrder.Linear,
        )
        return mesh, f"fallback_after_refinement_error: {exc}"


# ------------------------------------------------------------
# Geometry screening
# ------------------------------------------------------------

supported_geometry_infos = []

for geometry_file_path in geometry_paths:
    geom_name = os.path.basename(geometry_file_path)
    screening = screen_step_geometry(geometry_file_path)
    if geom_name in excluded_geometry_names:
        screening = {
            "geometry_type": "excluded_by_user",
            "is_supported_for_meshing": False,
            "reason": "manually excluded from mesh pool after previous Dr.Q run",
        }

    geometry_screening_summary.append(
        {
            "geometry": geom_name,
            "geometry_path": geometry_file_path,
            "geometry_type": screening["geometry_type"],
            "is_supported_for_meshing": screening["is_supported_for_meshing"],
            "reason": screening["reason"],
        }
    )

    log_message(
        f"Geometry screening {geom_name}: "
        f"type={screening['geometry_type']}, "
        f"supported={screening['is_supported_for_meshing']}, "
        f"reason={screening['reason']}"
    )

    if screening["is_supported_for_meshing"]:
        supported_geometry_infos.append(
            {
                "path": geometry_file_path,
                "name": geom_name,
                "screening": screening,
            }
        )
    else:
        mesh_quality_summary.append(
            {
                "geometry": geom_name,
                "geometry_path": geometry_file_path,
                "geometry_type": screening["geometry_type"],
                "geometry_screening_status": "skipped_before_meshing",
                "geometry_screening_reason": screening["reason"],
                "size_factor": "",
                "target_quality": "",
                "maximum_refinement": "",
                "refinement_angle_degrees": "",
                "automatic_refinement_status": "not_run",
                "min_quality": "",
                "avg_quality": "",
                "num_elements": "",
                "num_nodes": "",
                "runtime_seconds": "",
                "status": "skipped_geometry",
                "error": screening["reason"],
            }
        )

write_csv(geometry_screening_csv_path, geometry_screening_summary, screening_fieldnames)
write_csv(csv_path, mesh_quality_summary, fieldnames)

log_message(f"Geometry screening CSV written to {geometry_screening_csv_path}")
log_message(f"Supported geometries for meshing: {len(supported_geometry_infos)}")
log_message(
    f"Skipped geometries before meshing: {len(geometry_paths) - len(supported_geometry_infos)}"
)

filtered_total_runs = len(supported_geometry_infos) * len(parameter_combinations)
log_message(f"Total planned mesh runs after geometry filtering: {filtered_total_runs}")

if filtered_total_runs == 0:
    log_message("No geometries passed screening. Finished without mesh runs.")


# ------------------------------------------------------------
# Main mesh loop
# ------------------------------------------------------------

run_counter = 0

for geometry_info in supported_geometry_infos:
    geometry_file_path = geometry_info["path"]
    geom_name = geometry_info["name"]
    screening = geometry_info["screening"]

    for size_factor, target_quality, maximum_refinement in parameter_combinations:
        run_counter += 1

        if automatic_refinement_enabled:
            parameter_log = (
                f"size_factor={size_factor} | "
                f"refinement_angle_degrees={refinement_angle_degrees} | "
                f"maximum_refinement={maximum_refinement}"
            )
        else:
            parameter_log = (
                f"size_factor={size_factor} | "
                "automatic_refinement=disabled"
            )

        log_message(f"[{run_counter}/{filtered_total_runs}] Meshing {geom_name} | {parameter_log}")

        row = {
            "geometry": geom_name,
            "geometry_path": geometry_file_path,
            "geometry_type": screening["geometry_type"],
            "geometry_screening_status": "accepted_for_meshing",
            "geometry_screening_reason": screening["reason"],
            "size_factor": size_factor,
            "target_quality": target_quality,
            "maximum_refinement": maximum_refinement,
            "refinement_angle_degrees": (
                refinement_angle_degrees if automatic_refinement_enabled else ""
            ),
            "automatic_refinement_status": "pending" if automatic_refinement_enabled else "disabled",
            "min_quality": "",
            "avg_quality": "",
            "num_elements": "",
            "num_nodes": "",
            "runtime_seconds": "",
            "status": "",
            "error": "",
        }

        start_time = time.time()
        automatic_refinement_status = row["automatic_refinement_status"]

        try:
            mesh, automatic_refinement_status = generate_mesh_safely(
                geometry_file_path,
                materials,
                size_factor=size_factor,
                maximum_refinement=maximum_refinement,
            )

            runtime_seconds = time.time() - start_time
            min_quality, avg_quality = extract_mesh_quality(mesh)

            num_elements = get_optional_mesh_value(
                mesh,
                [
                    "element_count",
                    "number_of_elements",
                    "num_elements",
                    "n_elements",
                    "elements_count",
                    "elements",
                ],
            )
            num_nodes = get_optional_mesh_value(
                mesh,
                [
                    "node_count",
                    "number_of_nodes",
                    "num_nodes",
                    "n_nodes",
                    "nodes_count",
                    "nodes",
                ],
            )

            row.update(
                {
                    "min_quality": float(min_quality),
                    "avg_quality": float(avg_quality),
                    "num_elements": num_elements,
                    "num_nodes": num_nodes,
                    "runtime_seconds": float(runtime_seconds),
                    "automatic_refinement_status": automatic_refinement_status,
                    "status": "ok",
                    "error": "",
                }
            )

            log_message(
                f"OK {geom_name}: "
                f"{parameter_log}, "
                f"min_quality={min_quality}, "
                f"avg_quality={avg_quality}, "
                f"elements={num_elements}, "
                f"nodes={num_nodes}, "
                f"runtime_seconds={runtime_seconds}"
            )

        except KeyboardInterrupt:
            runtime_seconds = time.time() - start_time
            row.update(
                {
                    "runtime_seconds": float(runtime_seconds),
                    "automatic_refinement_status": automatic_refinement_status,
                    "status": "interrupted",
                    "error": "KeyboardInterrupt",
                }
            )
            mesh_quality_summary.append(row)
            write_csv(csv_path, mesh_quality_summary, fieldnames)
            log_message("Interrupted by user. Partial CSV written.")
            raise

        except SystemExit:
            raise

        except BaseException as exc:
            runtime_seconds = time.time() - start_time
            row.update(
                {
                    "runtime_seconds": float(runtime_seconds),
                    "automatic_refinement_status": automatic_refinement_status,
                    "status": "failed",
                    "error": str(exc),
                }
            )

            log_message(
                f"FAILED {geom_name}: "
                f"{parameter_log}, "
                f"runtime_seconds={runtime_seconds}, "
                f"error={exc}"
            )

        mesh_quality_summary.append(row)
        write_csv(csv_path, mesh_quality_summary, fieldnames)


# ------------------------------------------------------------
# Final logs
# ------------------------------------------------------------

log_message(f"CSV written to {csv_path}")
log_message(f"Geometry screening CSV written to {geometry_screening_csv_path}")
log_message("Finished mesh test run.")
