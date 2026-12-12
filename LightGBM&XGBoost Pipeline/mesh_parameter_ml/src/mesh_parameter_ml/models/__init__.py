"""Model training and policy modules."""

from __future__ import annotations


def require_lightgbm() -> object:
    """Import LightGBM with a clear installation hint."""
    try:
        import lightgbm as lgb
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "LightGBM ist nicht installiert oder konnte nicht importiert werden. "
            "Installationshinweis: pip install lightgbm"
        ) from exc
    return lgb
