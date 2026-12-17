"""SHADOW mode storage (chair decision 6): the quant forecast is saved for later scoring, never posted.

Written to ``$FORECAST_CACHE_DIR/quant_shadow/<post_id>.json``, which the forecast loop persists with
``actions/cache`` (not public, chair decision 3). Never logged: the record holds the forecast.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from metaculus_bot.constants import FORECAST_CACHE_DIR_ENV

logger = logging.getLogger(__name__)


def shadow_dir() -> Path | None:
    raw = os.getenv(FORECAST_CACHE_DIR_ENV, "").strip()
    return Path(raw) / "quant_shadow" if raw else None


def save_shadow(post_id: int | None, record: dict[str, Any], directory: Path | None = None) -> Path | None:
    directory = directory if directory is not None else shadow_dir()
    if directory is None or post_id is None:
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{post_id}.json"
        path.write_text(json.dumps(record, default=str, sort_keys=True), encoding="utf-8")
        return path
    except OSError as exc:
        logger.warning("QUANT_SHADOW_WRITE_FAILED: post=%s error=%s", post_id, type(exc).__name__)
        return None
