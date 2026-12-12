#!/usr/bin/env python3
"""
Extract geometric feature indicators from STEP files for later mesher tuning.

This version is intentionally FreeCAD-only. It expects the script to be run
with FreeCAD's Python or with FreeCAD available on PYTHONPATH, and it uses the
CAD kernel for real edge lengths, face areas, bounding boxes, radii, and face
proxies.

Default input is the parent folder of this script, so it can be placed in a
subfolder next to the STEP files and run without extra arguments.
"""

from __future__ import print_function

import argparse
import csv
import json
import math
import os
import re
import sys
import traceback
from collections import Counter
from pathlib import Path



PRIORITY_COLUMNS = [
    "file",
    "status",
    "backend",
    "error",
    "file_size_bytes",
    "entity_count",
    "bbox_dx",
    "bbox_dy",
    "bbox_dz",
    "bbox_diag",
    "bbox_aspect_ratio",
    "solid_count",
    "shell_count",
    "face_count",
    "edge_count",
    "vertex_count",
    "edge_length_count",
    "edge_length_min",
    "edge_length_p01",
    "edge_length_p05",
    "edge_length_p10",
    "edge_length_median",
    "edge_length_p90",
    "edge_length_max",
    "geometry_noise_floor",
    "degenerate_edge_count_lt_noise_floor",
    "degenerate_edge_ratio_lt_noise_floor",
    "effective_edge_length_count",
    "effective_edge_length_min",
    "effective_edge_length_p01",
    "effective_edge_length_p05",
    "effective_edge_length_p10",
    "effective_edge_length_median",
    "effective_edge_length_p90",
    "effective_edge_length_max",
    "face_area_count",
    "face_area_min",
    "face_area_p01",
    "face_area_p05",
    "face_area_p10",
    "face_area_median",
    "face_area_p90",
    "face_area_max",
    "face_aspect_proxy_count",
    "face_aspect_proxy_p90",
    "face_aspect_proxy_p95",
    "face_aspect_proxy_max",
    "circle_radius_count",
    "circle_radius_min",
    "circle_radius_p05",
    "circle_radius_median",
    "circle_radius_max",
    "cylinder_radius_count",
    "cylinder_radius_min",
    "cylinder_radius_p05",
    "cylinder_radius_median",
    "cylinder_radius_max",
    "small_feature_size_estimate",
    "small_feature_ratio_to_bbox",
    "small_edge_count_lt_0_001_bbox",
    "small_edge_ratio_lt_0_001_bbox",
    "small_edge_count_lt_0_005_bbox",
    "small_edge_ratio_lt_0_005_bbox",
    "small_face_count_lt_0_0001_bbox_area",
    "small_face_ratio_lt_0_0001_bbox_area",
    "curved_entity_count",
    "curved_entity_ratio",
    "suggested_small_feature_tolerance_start",
    "suggested_detection_mode_hint",
    "suggested_min_aspect_ratio_start",
    "suggestion_notes",
]


def parse_args():
    script_dir = Path(__file__).resolve().parent
    default_input = script_dir.parent
    default_output = script_dir / "results"

    parser = argparse.ArgumentParser(
        description="Extract STEP geometry feature indicators for mesher parameter analysis."
    )
    parser.add_argument(
        "--input",
        default=str(default_input),
        help="STEP file or folder with STEP/STP files. Default: parent folder of this script.",
    )
    parser.add_argument(
        "--output",
        default=str(default_output),
        help="Output folder for CSV/JSON results. Default: step_feature_analysis/results.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search STEP files recursively under --input.",
    )
    parser.add_argument(
        "--freecad-lib",
        default=None,
        help="Optional path to FreeCAD's lib/bin folder if FreeCAD is installed but not on PYTHONPATH.",
    )
    parser.add_argument(
        "--json-per-file",
        action="store_true",
        help="Also write one JSON feature file per STEP file.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed backend errors.",
    )
    return parser.parse_args()


def finite_number(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def clean_values(values, positive=False):
    cleaned = []
    for value in values:
        v = finite_number(value)
        if v is None:
            continue
        if positive and v <= 0.0:
            continue
        cleaned.append(v)
    return cleaned


def percentile(values, p):
    vals = sorted(clean_values(values))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * (float(p) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    weight = pos - lo
    return vals[lo] * (1.0 - weight) + vals[hi] * weight


def add_distribution(row, prefix, values, positive=False):
    vals = clean_values(values, positive=positive)
    row[prefix + "_count"] = len(vals)
    for name, p in [
        ("min", 0),
        ("p01", 1),
        ("p05", 5),
        ("p10", 10),
        ("median", 50),
        ("p90", 90),
        ("p95", 95),
        ("p99", 99),
        ("max", 100),
    ]:
        row[prefix + "_" + name] = percentile(vals, p)
    row[prefix + "_mean"] = (sum(vals) / len(vals)) if vals else None


def maybe_add_freecad_path(path):
    if not path:
        return
    p = str(Path(path).resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")


def import_freecad(freecad_lib=None):
    maybe_add_freecad_path(freecad_lib)
    import FreeCAD  # noqa: F401
    import Part

    return Part


def face_bbox_aspect(face):
    try:
        bb = face.BoundBox
        dims = [float(bb.XLength), float(bb.YLength), float(bb.ZLength)]
    except Exception:
        return None

    max_dim = max(dims) if dims else 0.0
    eps = max(max_dim, 1.0) * 1.0e-12
    nonzero = [d for d in dims if d > eps]
    if len(nonzero) < 2:
        return None
    return max(nonzero) / min(nonzero)


def curve_radius(curve):
    for attr in ["Radius", "MajorRadius", "MinorRadius"]:
        if hasattr(curve, attr):
            try:
                v = float(getattr(curve, attr))
            except Exception:
                continue
            if v > 0:
                return v
    return None


def safe_attr_float(obj, attr):
    try:
        return finite_number(getattr(obj, attr))
    except Exception:
        return None


def analyze_with_freecad(step_path, freecad_lib=None):
    Part = import_freecad(freecad_lib)

    shape = Part.Shape()
    shape.read(str(step_path))

    row = {
        "file": step_path.name,
        "file_size_bytes": step_path.stat().st_size,
        "backend": "freecad",
        "status": "ok",
        "error": None,
    }

    bb = shape.BoundBox
    dx = float(bb.XLength)
    dy = float(bb.YLength)
    dz = float(bb.ZLength)
    diag = math.sqrt(dx * dx + dy * dy + dz * dz)
    dims = [d for d in [dx, dy, dz] if d > max(diag, 1.0) * 1.0e-12]

    row.update(
        {
            "bbox_min_x": float(bb.XMin),
            "bbox_min_y": float(bb.YMin),
            "bbox_min_z": float(bb.ZMin),
            "bbox_max_x": float(bb.XMax),
            "bbox_max_y": float(bb.YMax),
            "bbox_max_z": float(bb.ZMax),
            "bbox_dx": dx,
            "bbox_dy": dy,
            "bbox_dz": dz,
            "bbox_diag": diag,
            "bbox_aspect_ratio": (max(dims) / min(dims)) if len(dims) >= 2 else None,
            "solid_count": len(getattr(shape, "Solids", [])),
            "shell_count": len(getattr(shape, "Shells", [])),
            "face_count": len(getattr(shape, "Faces", [])),
            "edge_count": len(getattr(shape, "Edges", [])),
            "vertex_count": len(getattr(shape, "Vertexes", [])),
            "volume": safe_attr_float(shape, "Volume"),
            "surface_area": safe_attr_float(shape, "Area"),
        }
    )

    edge_lengths = []
    circle_radii = []
    edge_curve_types = Counter()
    for edge in getattr(shape, "Edges", []):
        try:
            length = float(edge.Length)
            if length > 0:
                edge_lengths.append(length)
        except Exception:
            pass
        try:
            curve = edge.Curve
            edge_curve_types[type(curve).__name__] += 1
            r = curve_radius(curve)
            if r is not None:
                circle_radii.append(r)
        except Exception:
            pass

    face_areas = []
    face_aspects = []
    cylinder_radii = []
    surface_types = Counter()
    for face in getattr(shape, "Faces", []):
        try:
            area = float(face.Area)
            if area > 0:
                face_areas.append(area)
        except Exception:
            pass
        aspect = face_bbox_aspect(face)
        if aspect is not None:
            face_aspects.append(aspect)
        try:
            surface = face.Surface
            surface_types[type(surface).__name__] += 1
            r = curve_radius(surface)
            if r is not None:
                cylinder_radii.append(r)
        except Exception:
            pass

    add_distribution(row, "edge_length", edge_lengths, positive=True)
    add_distribution(row, "face_area", face_areas, positive=True)
    add_distribution(row, "face_aspect_proxy", face_aspects, positive=True)
    add_distribution(row, "circle_radius", circle_radii, positive=True)
    add_distribution(row, "cylinder_radius", cylinder_radii, positive=True)

    for key, value in edge_curve_types.items():
        row["freecad_curve_" + key.lower() + "_count"] = value
    for key, value in surface_types.items():
        row["freecad_surface_" + key.lower() + "_count"] = value

    add_common_derived_features(row, edge_lengths=edge_lengths, face_areas=face_areas)
    return row


def get_num(row, key):
    return finite_number(row.get(key))


def get_count(row, key):
    value = get_num(row, key)
    return int(value) if value is not None else 0


def sum_counts(row, keys):
    return sum(get_count(row, key) for key in keys)


def sum_freecad_type_counts(row, tokens):
    total = 0
    for key, value in row.items():
        lower_key = str(key).lower()
        if not (
            lower_key.startswith("freecad_curve_")
            or lower_key.startswith("freecad_surface_")
        ):
            continue
        if any(token in lower_key for token in tokens):
            total += int(finite_number(value) or 0)
    return total


def add_common_derived_features(row, edge_lengths=None, face_areas=None):
    diag = get_num(row, "bbox_diag")

    raw_edges = clean_values(edge_lengths or [], positive=True)
    raw_faces = clean_values(face_areas or [], positive=True)

    # Edges below this relative floor are usually topological/numerical residue,
    # not mesher-relevant geometric features. Keep the raw distribution, but
    # drive parameter hints from the effective distribution.
    noise_floor = max(diag * 1.0e-9, 1.0e-12) if diag and diag > 0 else 1.0e-12
    row["geometry_noise_floor"] = noise_floor

    if raw_edges:
        effective_edges = [v for v in raw_edges if v >= noise_floor]
        degenerate_count = len(raw_edges) - len(effective_edges)
        row["degenerate_edge_count_lt_noise_floor"] = degenerate_count
        row["degenerate_edge_ratio_lt_noise_floor"] = degenerate_count / float(len(raw_edges))
        add_distribution(row, "effective_edge_length", effective_edges, positive=True)
    else:
        effective_edges = []
        row["degenerate_edge_count_lt_noise_floor"] = None
        row["degenerate_edge_ratio_lt_noise_floor"] = None

    face_noise_floor = noise_floor * noise_floor
    if raw_faces:
        effective_faces = [v for v in raw_faces if v >= face_noise_floor]
        add_distribution(row, "effective_face_area", effective_faces, positive=True)
    else:
        effective_faces = []

    edge_p05 = get_num(row, "effective_edge_length_p05") or get_num(row, "edge_length_p05")
    edge_min = get_num(row, "effective_edge_length_min") or get_num(row, "edge_length_min")
    face_area_p05 = get_num(row, "effective_face_area_p05") or get_num(row, "face_area_p05")
    circle_min = get_num(row, "circle_radius_min")
    cyl_min = get_num(row, "cylinder_radius_min")

    candidates = []
    if edge_p05 is not None and edge_p05 > 0:
        candidates.append(edge_p05)
    elif edge_min is not None and edge_min > 0:
        candidates.append(edge_min)
    if face_area_p05 is not None and face_area_p05 > 0:
        candidates.append(math.sqrt(face_area_p05))
    if circle_min is not None and circle_min > 0:
        candidates.append(2.0 * circle_min)
    if cyl_min is not None and cyl_min > 0:
        candidates.append(2.0 * cyl_min)

    small_feature_size = min(candidates) if candidates else None
    row["small_feature_size_estimate"] = small_feature_size
    row["small_feature_ratio_to_bbox"] = (
        small_feature_size / diag if small_feature_size is not None and diag and diag > 0 else None
    )

    # Prefer exact small-edge flags from effective values. Fall back to percentile-based
    # estimates for imported summary rows.
    edge_count = get_num(row, "effective_edge_length_count") or get_num(row, "edge_length_count") or 0
    edge_p01 = get_num(row, "effective_edge_length_p01") or get_num(row, "edge_length_p01")
    edge_p05_local = get_num(row, "effective_edge_length_p05") or get_num(row, "edge_length_p05")
    for rel, label in [(0.001, "0_001"), (0.005, "0_005")]:
        threshold = diag * rel if diag and diag > 0 else None
        approx_count = None
        approx_ratio = None
        if threshold is not None and effective_edges:
            approx_count = sum(1 for v in effective_edges if v < threshold)
            approx_ratio = approx_count / float(len(effective_edges))
        elif threshold is not None and edge_count:
            if edge_p05_local is not None and edge_p05_local < threshold:
                approx_count = max(1, int(round(edge_count * 0.05)))
                approx_ratio = approx_count / float(edge_count)
            elif edge_p01 is not None and edge_p01 < threshold:
                approx_count = max(1, int(round(edge_count * 0.01)))
                approx_ratio = approx_count / float(edge_count)
            else:
                approx_count = 0
                approx_ratio = 0.0
        row["small_edge_count_lt_" + label + "_bbox"] = approx_count
        row["small_edge_ratio_lt_" + label + "_bbox"] = approx_ratio

    face_count = get_num(row, "effective_face_area_count") or get_num(row, "face_area_count") or 0
    face_area_p01 = get_num(row, "effective_face_area_p01") or get_num(row, "face_area_p01")
    face_area_p05_local = get_num(row, "effective_face_area_p05") or get_num(row, "face_area_p05")
    area_threshold = diag * diag * 0.0001 if diag and diag > 0 else None
    small_face_count = None
    small_face_ratio = None
    if area_threshold is not None and effective_faces:
        small_face_count = sum(1 for v in effective_faces if v < area_threshold)
        small_face_ratio = small_face_count / float(len(effective_faces))
    elif area_threshold is not None and face_count:
        if face_area_p05_local is not None and face_area_p05_local < area_threshold:
            small_face_count = max(1, int(round(face_count * 0.05)))
            small_face_ratio = small_face_count / float(face_count)
        elif face_area_p01 is not None and face_area_p01 < area_threshold:
            small_face_count = max(1, int(round(face_count * 0.01)))
            small_face_ratio = small_face_count / float(face_count)
        else:
            small_face_count = 0
            small_face_ratio = 0.0
    row["small_face_count_lt_0_0001_bbox_area"] = small_face_count
    row["small_face_ratio_lt_0_0001_bbox_area"] = small_face_ratio

    curved_count = sum_counts(row, [
        "entity_circle_count",
        "entity_ellipse_count",
        "entity_b_spline_curve_with_knots_count",
        "entity_b_spline_surface_with_knots_count",
        "entity_cylindrical_surface_count",
        "entity_conical_surface_count",
        "entity_spherical_surface_count",
        "entity_toroidal_surface_count",
    ])
    curved_count += sum_freecad_type_counts(
        row,
        [
            "circle",
            "ellipse",
            "bspline",
            "bezier",
            "cylinder",
            "cone",
            "sphere",
            "torus",
            "toroid",
        ],
    )
    row["curved_entity_count"] = curved_count
    denominator = get_num(row, "entity_count")
    if not denominator:
        denominator = (get_num(row, "edge_count") or 0) + (get_num(row, "face_count") or 0)
    row["curved_entity_ratio"] = curved_count / denominator if denominator else None

    add_parameter_hints(row)


def add_parameter_hints(row):
    diag = get_num(row, "bbox_diag")
    small_feature = get_num(row, "small_feature_size_estimate")
    small_ratio = get_num(row, "small_feature_ratio_to_bbox")
    small_edge_ratio = get_num(row, "small_edge_ratio_lt_0_005_bbox") or 0.0
    small_face_ratio = get_num(row, "small_face_ratio_lt_0_0001_bbox_area") or 0.0
    curved_count = int(get_num(row, "curved_entity_count") or 0)
    bspline_count = sum_counts(
        row,
        [
            "entity_b_spline_curve_with_knots_count",
            "entity_b_spline_surface_with_knots_count",
        ],
    ) + sum_freecad_type_counts(row, ["bspline", "bezier"])
    cylinder_count = get_count(row, "entity_cylindrical_surface_count") + sum_freecad_type_counts(
        row, ["cylinder"]
    )
    circle_count = get_count(row, "entity_circle_count") + sum_freecad_type_counts(
        row, ["circle"]
    )
    face_aspect_p95 = get_num(row, "face_aspect_proxy_p95")
    bbox_aspect = get_num(row, "bbox_aspect_ratio")

    if small_feature is not None and small_feature > 0:
        # Conservative starting point: preserve features around p05 instead of wiping them out.
        tol = 0.25 * small_feature
        if diag and diag > 0:
            tol = max(tol, diag * 1.0e-7)
        row["suggested_small_feature_tolerance_start"] = tol
    else:
        row["suggested_small_feature_tolerance_start"] = diag * 1.0e-4 if diag and diag > 0 else None

    notes = []
    if small_ratio is not None:
        notes.append("small_feature_ratio={:.3g}".format(small_ratio))
    if small_edge_ratio:
        notes.append("short_edge_ratio_0.5pct_bbox={:.3g}".format(small_edge_ratio))
    if small_face_ratio:
        notes.append("small_face_ratio={:.3g}".format(small_face_ratio))

    if (small_ratio is not None and small_ratio < 0.002) or small_edge_ratio > 0.08 or small_face_ratio > 0.08:
        if curved_count > 0:
            mode = "small_features_plus_curvature"
        else:
            mode = "small_features"
    elif bspline_count > 0:
        mode = "curvature_or_nurbs"
    elif cylinder_count > 0 or circle_count > 0:
        mode = "holes_cylinders"
    else:
        mode = "standard"
    row["suggested_detection_mode_hint"] = mode

    aspect_driver = max(
        [v for v in [face_aspect_p95, bbox_aspect] if v is not None] or [1.0]
    )
    if aspect_driver >= 50:
        min_ar = 0.02
    elif aspect_driver >= 15:
        min_ar = 0.05
    else:
        min_ar = 0.10
    row["suggested_min_aspect_ratio_start"] = min_ar
    notes.append("aspect_driver={:.3g}".format(aspect_driver))
    notes.append("hints_are_start_values_for_parameter_sweep")
    row["suggestion_notes"] = "; ".join(notes)


def analyze_file(step_path, freecad_lib=None, verbose=False):
    try:
        return analyze_with_freecad(step_path, freecad_lib=freecad_lib)
    except Exception as exc:
        row = {
            "file": step_path.name,
            "file_size_bytes": step_path.stat().st_size if step_path.exists() else None,
            "backend": "freecad",
            "status": "error",
            "error": str(exc),
        }
        if verbose:
            row["traceback"] = traceback.format_exc()
        return row


def natural_key(path):
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def find_step_files(input_path, recursive=False):
    p = Path(input_path).resolve()
    if p.is_file():
        return [p] if p.suffix.lower() in [".step", ".stp"] else []
    pattern = "**/*" if recursive else "*"
    files = [
        f
        for f in p.glob(pattern)
        if f.is_file() and f.suffix.lower() in [".step", ".stp"]
    ]
    return sorted(files, key=natural_key)


def write_csv(rows, csv_path):
    fieldnames = []
    for col in PRIORITY_COLUMNS:
        if any(col in row for row in rows):
            fieldnames.append(col)
    extras = sorted({key for row in rows for key in row.keys()} - set(fieldnames))
    fieldnames.extend(extras)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    step_files = find_step_files(input_path, recursive=args.recursive)
    if not step_files:
        print("No STEP/STP files found under: {}".format(input_path), file=sys.stderr)
        return 2

    rows = []
    for i, step_file in enumerate(step_files, start=1):
        print("[{}/{}] {}".format(i, len(step_files), step_file.name))
        row = analyze_file(
            step_file,
            freecad_lib=args.freecad_lib,
            verbose=args.verbose,
        )
        rows.append(row)

        if args.json_per_file:
            per_file = output_path / (step_file.stem + ".features.json")
            with per_file.open("w", encoding="utf-8") as f:
                json.dump(row, f, indent=2, sort_keys=True)

    csv_path = output_path / "step_geometry_features.csv"
    json_path = output_path / "step_geometry_features.json"
    write_csv(rows, csv_path)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, sort_keys=True)

    ok_count = sum(1 for r in rows if r.get("status") == "ok")
    backends = Counter(r.get("backend") for r in rows)
    print("")
    print("Done. Analysed {} files, {} ok.".format(len(rows), ok_count))
    print("Backends: {}".format(", ".join("{}={}".format(k, v) for k, v in sorted(backends.items()))))
    print("CSV:  {}".format(csv_path))
    print("JSON: {}".format(json_path))
    return 0 if ok_count == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
