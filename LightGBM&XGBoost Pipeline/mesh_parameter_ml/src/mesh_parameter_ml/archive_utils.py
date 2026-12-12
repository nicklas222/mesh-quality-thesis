"""Archive preparation helpers for STEP datasets."""

from __future__ import annotations

import json
import logging
import time
import zipfile
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

STEP_SUFFIXES = {".step", ".stp"}
ZIP_SUFFIXES = {".zip"}
SEVEN_ZIP_SUFFIXES = {".7z"}


def find_step_files(root: str | Path) -> list[Path]:
    """Find STEP files recursively below a directory or return a single STEP file."""
    path = Path(root)
    if path.is_file() and path.suffix.lower() in STEP_SUFFIXES:
        return [path]
    if not path.exists() or not path.is_dir():
        return []
    files: list[Path] = []
    for suffix in ["*.step", "*.STEP", "*.stp", "*.STP"]:
        files.extend(path.rglob(suffix))
    return sorted({file.resolve() for file in files})


def limit_files(files: list[Path], max_files: int | None = None) -> list[Path]:
    """Limit a sorted file list when requested."""
    if max_files is None:
        return files
    return files[: max(0, int(max_files))]


def prepare_step_source(
    source: str | Path,
    extraction_root: str | Path,
    force_extract: bool = False,
    max_files: int | None = None,
) -> tuple[list[Path], list[Path]]:
    """Return STEP files, extracting archives when no plain STEP files are found.

    The function intentionally prefers .zip archives over .7z archives when both
    exist in the same folder. This avoids extracting duplicate ABC chunk content
    from both the combined ZIP and the original 7z chunks.
    """
    source_path = Path(source)
    if not source_path.exists():
        raise FileNotFoundError(f"STEP-Quelle nicht gefunden: {source_path}")

    direct_files = find_step_files(source_path)
    if direct_files:
        return limit_files(direct_files, max_files), []

    archives = _select_archives(source_path)
    if not archives:
        raise FileNotFoundError(
            f"Keine STEP-Dateien in {source_path} gefunden. "
            "Erwartet werden .step/.stp Dateien oder ein .zip/.7z Archiv mit STEP-Dateien."
        )

    extracted_roots: list[Path] = []
    for archive in archives:
        target = Path(extraction_root) / archive.stem
        extract_archive(archive, target, force=force_extract, max_files=max_files)
        extracted_roots.append(target)

    files: list[Path] = []
    for root in extracted_roots:
        files.extend(find_step_files(root))
    files = limit_files(sorted({file.resolve() for file in files}), max_files)
    if not files:
        archive_names = ", ".join(str(archive) for archive in archives)
        raise FileNotFoundError(f"Archive entpackt, aber keine STEP-Dateien gefunden: {archive_names}")
    return files, extracted_roots


def extract_archive(
    archive_path: str | Path,
    target_dir: str | Path,
    force: bool = False,
    max_files: int | None = None,
) -> Path:
    """Extract a ZIP or optional 7z archive with resume markers."""
    archive = Path(archive_path)
    target = Path(target_dir)
    marker = target / ".extract_complete.json"
    existing_steps = find_step_files(target)
    if _marker_valid(marker, archive, max_files=max_files) and not force and existing_steps:
        LOGGER.info("Archiv bereits entpackt: %s", target)
        return target
    if max_files is not None and len(existing_steps) >= int(max_files) and not force:
        LOGGER.warning(
            "Nutze vorhandene Teilentpackung mit %d STEP-Dateien für Testlimit max_files=%d: %s",
            len(existing_steps),
            int(max_files),
            target,
        )
        _write_marker(marker, archive, int(max_files), max_files=max_files, partial=True)
        return target

    target.mkdir(parents=True, exist_ok=True)
    suffix = archive.suffix.lower()
    limit_text = f" (max_files={max_files})" if max_files is not None else ""
    LOGGER.info("Entpacke Archiv %s nach %s%s", archive, target, limit_text)
    if suffix in ZIP_SUFFIXES:
        _extract_zip_safe(archive, target, max_files=max_files)
    elif suffix in SEVEN_ZIP_SUFFIXES:
        _extract_7z_optional(archive, target)
    else:
        raise ValueError(f"Nicht unterstütztes Archivformat: {archive}")
    _write_marker(marker, archive, len(find_step_files(target)), max_files=max_files, partial=max_files is not None)
    return target


def _select_archives(source_path: Path) -> list[Path]:
    if source_path.is_file() and source_path.suffix.lower() in ZIP_SUFFIXES | SEVEN_ZIP_SUFFIXES:
        return [source_path]
    if not source_path.is_dir():
        return []
    zips = sorted(source_path.glob("*.zip"))
    if zips:
        return zips
    return sorted(source_path.glob("*.7z"))


def _extract_zip_safe(archive: Path, target: Path, max_files: int | None = None) -> None:
    target_resolved = target.resolve()
    with zipfile.ZipFile(archive) as handle:
        members = handle.infolist()
        step_members = [
            member
            for member in members
            if not member.is_dir() and Path(member.filename).suffix.lower() in STEP_SUFFIXES
        ]
        if max_files is not None:
            allowed_step_names = {member.filename for member in step_members[: int(max_files)]}
            members_to_extract = [
                member
                for member in members
                if member.is_dir() or member.filename in allowed_step_names
            ]
        else:
            members_to_extract = members
        for member in members_to_extract:
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(target_resolved):
                raise ValueError(f"Unsicherer Archivpfad verhindert: {member.filename}")
        for member in members_to_extract:
            handle.extract(member, target)


def _extract_7z_optional(archive: Path, target: Path) -> None:
    try:
        import py7zr  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "7z-Archive benötigen das optionale Paket py7zr. "
            "Installationshinweis: python -m pip install py7zr. "
            "Wenn ein kombiniertes ZIP vorhanden ist, nutze bevorzugt dieses ZIP."
        ) from exc
    with py7zr.SevenZipFile(archive, mode="r") as handle:
        handle.extractall(path=target)


def _marker_valid(marker: Path, archive: Path, max_files: int | None = None) -> bool:
    if not marker.exists():
        return False
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        stat = archive.stat()
        return (
            payload.get("archive_name") == archive.name
            and int(payload.get("archive_size_bytes", -1)) == int(stat.st_size)
            and float(payload.get("archive_mtime", -1.0)) == float(stat.st_mtime)
            and payload.get("max_files") == max_files
        )
    except Exception:
        return False


def _write_marker(
    marker: Path,
    archive: Path,
    step_count: int,
    max_files: int | None = None,
    partial: bool = False,
) -> None:
    stat = archive.stat()
    payload: dict[str, Any] = {
        "archive_name": archive.name,
        "archive_size_bytes": stat.st_size,
        "archive_mtime": stat.st_mtime,
        "step_count": step_count,
        "max_files": max_files,
        "partial": partial,
        "extracted_at_unix": time.time(),
    }
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
