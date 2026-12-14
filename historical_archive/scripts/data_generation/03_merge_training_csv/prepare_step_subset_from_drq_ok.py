#!/usr/bin/env python3
"""Prepare a STEP subset from a Dr.Q mesh_quality_summary.csv.

This is the local helper used before running the FreeCAD feature extractor.
It copies only the geometries that are usable for training into a small subset
folder and writes a manifest for traceability.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def file_name(value: object) -> str:
    name = Path(str(value)).name
    return name[:-4] + "step" if name.lower().endswith(".stp") else name


def file_sort_key(name: str) -> tuple[int, str]:
    digits = "".join(ch for ch in name if ch.isdigit())
    return (int(digits) if digits else 0, name)


def choose_file_column(df: pd.DataFrame) -> str:
    for col in ("file", "geometry", "geometry_path"):
        if col in df.columns:
            return col
    candidates = [c for c in df.columns if "geom" in c.lower() or "file" in c.lower()]
    raise ValueError(f"No file/geometry column found. Candidates: {candidates}")


def select_files(df: pd.DataFrame, mode: str, min_ok_rows: int) -> list[str]:
    status = df["_status"]
    table = df.pivot_table(index="_file", columns="_status", values=df.columns[0], aggfunc="count", fill_value=0)
    table["total"] = table.sum(axis=1)
    ok_counts = table["ok"] if "ok" in table.columns else pd.Series(0, index=table.index)
    failed_counts = table["failed"] if "failed" in table.columns else pd.Series(0, index=table.index)

    if mode == "complete-ok":
        selected = table[(ok_counts >= min_ok_rows) & (failed_counts == 0)].index
    elif mode == "any-ok":
        selected = table[ok_counts > 0].index
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    return sorted(selected.astype(str).tolist(), key=file_sort_key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drq-csv", required=True, help="Path to mesh_quality_summary.csv")
    parser.add_argument("--step-dir", required=True, help="Folder containing all STEP files")
    parser.add_argument("--out-dir", required=True, help="Subset folder to create")
    parser.add_argument("--manifest", default="", help="Optional manifest CSV path")
    parser.add_argument(
        "--mode",
        choices=("complete-ok", "any-ok"),
        default="complete-ok",
        help="complete-ok keeps only geometries with a full successful parameter set.",
    )
    parser.add_argument("--min-ok-rows", type=int, default=9)
    args = parser.parse_args()

    drq_csv = Path(args.drq_csv)
    step_dir = Path(args.step_dir)
    out_dir = Path(args.out_dir)
    manifest = Path(args.manifest) if args.manifest else out_dir.parent / f"{out_dir.name}_manifest.csv"

    df = pd.read_csv(drq_csv)
    if "status" not in df.columns:
        raise ValueError("Dr.Q CSV must contain a status column.")

    file_col = choose_file_column(df)
    df["_file"] = df[file_col].map(file_name)
    df["_status"] = df["status"].astype(str).str.lower()

    files = select_files(df, args.mode, args.min_ok_rows)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in files:
        source = step_dir / name
        target = out_dir / name
        exists = source.exists()
        copied = False
        if exists:
            shutil.copy2(source, target)
            copied = target.exists()
        sub = df[df["_file"].eq(name)]
        rows.append(
            {
                "file": name,
                "source_path": str(source),
                "subset_path": str(target),
                "source_exists": exists,
                "copied": copied,
                "ok_rows": int(sub["_status"].eq("ok").sum()),
                "failed_rows": int(sub["_status"].eq("failed").sum()),
                "total_rows": int(len(sub)),
            }
        )

    manifest.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(manifest, index=False)

    summary = {
        "drq_csv": str(drq_csv),
        "step_dir": str(step_dir),
        "out_dir": str(out_dir),
        "manifest": str(manifest),
        "mode": args.mode,
        "selected_files": len(files),
        "missing_step_files": sum(1 for row in rows if not row["source_exists"]),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
