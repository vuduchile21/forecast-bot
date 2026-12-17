"""M2 routing modes (chair decision 6): per class, override | blend | defer | shadow. Default SHADOW.

``QUANT_CLASS_MODES`` is a comma list ``key=mode``. A key is a class (``price_rw``, ``fx_rw``,
``yield_rw``, ``count_nb``, ``space_weather``, ``econ_release``) or a series prefix (``cb``, ``kp``,
``usgs``...); a prefix entry beats its class entry. Every class not listed runs in SHADOW: the quant
forecast is computed and saved to the private cache for scoring, and never posted. A class moves to
override or blend only after it passes G2 (03b section 6), which is the owner's config change.

The effective route then narrows per question (03b section 5):
- override needs high confidence, fresh data, 0.5 <= h <= 30 days and no M3 conflict;
- medium confidence, or data up to 2x stale, gives blend at 0.5;
- an M3 conflict or a scale mismatch defers to the LLM; so does low confidence or any failure.
"""

from __future__ import annotations

import logging
import os
from enum import StrEnum

from metaculus_bot.constants import QUANT_CLASS_MODES_ENV

logger = logging.getLogger(__name__)


class QuantMode(StrEnum):
    OVERRIDE = "override"
    BLEND = "blend"
    DEFER = "defer"
    SHADOW = "shadow"


def parse_class_modes(raw: str | None) -> dict[str, QuantMode]:
    modes: dict[str, QuantMode] = {}
    for raw_item in (raw or "").split(","):
        item = raw_item.strip()
        if not item:
            continue
        key, _, value = item.partition("=")
        try:
            modes[key.strip()] = QuantMode(value.strip().lower())
        except ValueError:
            logger.warning("QUANT_CONFIG: ignoring %r (mode must be override|blend|defer|shadow)", item)
    return modes


def class_modes_from_env() -> dict[str, QuantMode]:
    return parse_class_modes(os.getenv(QUANT_CLASS_MODES_ENV))


def mode_for(series_id: str, series_class: str, modes: dict[str, QuantMode]) -> QuantMode:
    prefix = series_id.split(":", 1)[0]
    return modes.get(prefix) or modes.get(series_class) or QuantMode.SHADOW
