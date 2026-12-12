"""Shared IO, logging and stable identifier helpers."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

LOGGER = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    """Configure process logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def ensure_dir(path: str | Path) -> Path:
    """Create a directory and return it as Path."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def read_dataframe(path: str | Path) -> pd.DataFrame:
    """Read CSV or Parquet based on file suffix."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Datei nicht gefunden: {resolved}")
    suffix = resolved.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(resolved)
    if suffix == ".csv":
        return pd.read_csv(resolved)
    raise ValueError(f"Nicht unterstütztes Tabellenformat: {resolved}")


def write_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Write CSV or Parquet based on file suffix."""
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    suffix = resolved.suffix.lower()
    if suffix == ".parquet":
        try:
            df.to_parquet(resolved, index=index)
        except ImportError as exc:
            raise ImportError(
                "Parquet-Export benötigt pyarrow oder fastparquet. "
                "Installationshinweis: pip install pyarrow"
            ) from exc
    elif suffix == ".csv":
        df.to_csv(resolved, index=index)
    else:
        raise ValueError(f"Nicht unterstütztes Tabellenformat: {resolved}")
    LOGGER.info("Geschrieben: %s (%d Zeilen)", resolved, len(df))
    return resolved


def write_csv_and_parquet(df: pd.DataFrame, out_dir: str | Path, stem: str) -> tuple[Path, Path]:
    """Write a dataframe as Parquet and CSV."""
    out = ensure_dir(out_dir)
    parquet = write_dataframe(df, out / f"{stem}.parquet")
    csv = write_dataframe(df, out / f"{stem}.csv")
    return parquet, csv


def stable_json_hash(payload: dict[str, Any], prefix: str = "", length: int = 16) -> str:
    """Create a stable short hash for dictionaries."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()[:length]
    return f"{prefix}{digest}" if prefix else digest


def safe_float(value: Any, default: float = float("nan")) -> float:
    """Convert a value to float, returning default on failure."""
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def existing_key_set(path: str | Path, columns: Iterable[str]) -> set[tuple[Any, ...]]:
    """Return existing composite keys from a table if it exists."""
    resolved = Path(path)
    if not resolved.exists():
        return set()
    df = read_dataframe(resolved)
    missing = [column for column in columns if column not in df.columns]
    if missing:
        return set()
    return set(map(tuple, df[list(columns)].itertuples(index=False, name=None)))
