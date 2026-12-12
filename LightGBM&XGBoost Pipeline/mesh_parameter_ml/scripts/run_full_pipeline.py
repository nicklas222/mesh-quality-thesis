"""Convenience script for running the full local pipeline."""

from __future__ import annotations

from mesh_parameter_ml.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["run-all"]))
