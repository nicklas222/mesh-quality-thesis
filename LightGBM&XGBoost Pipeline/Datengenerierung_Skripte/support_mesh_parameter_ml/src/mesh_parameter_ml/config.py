"""Configuration loading and path handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def project_root_from_config(config_path: str | Path | None = None) -> Path:
    """Return the project root, using the config parent when available."""
    if config_path is None:
        return Path.cwd()
    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve().parent.parent if path.parent.name == "configs" else path.resolve().parent


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load a YAML configuration file."""
    path = Path(config_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"Konfiguration nicht gefunden: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config["_config_path"] = str(path.resolve())
    config["_project_root"] = str(project_root_from_config(path))
    return config


def resolve_path(config: dict[str, Any], value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(value)
    if path.is_absolute():
        return path
    return Path(config.get("_project_root", Path.cwd())).resolve() / path


def configured_path(config: dict[str, Any], key: str) -> Path:
    """Resolve a configured path from the paths section."""
    try:
        raw = config["paths"][key]
    except KeyError as exc:
        raise KeyError(f"Pfad '{key}' fehlt in der Konfiguration.") from exc
    return resolve_path(config, raw)


def ensure_configured_dirs(config: dict[str, Any]) -> None:
    """Create configured output directories."""
    for key in ["raw_dir", "processed_dir", "models_dir", "reports_dir", "mesh_dir"]:
        configured_path(config, key).mkdir(parents=True, exist_ok=True)
