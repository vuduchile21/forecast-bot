"""Shared isolation for the quant tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from metaculus_bot.quant import registry


@pytest.fixture(autouse=True)
def _fresh_geocode_cache() -> Iterator[None]:
    """registry.geocode caches per process; a test that geocodes must not hide the lookup from the next."""
    registry._GEOCODE_CACHE.clear()
    yield
    registry._GEOCODE_CACHE.clear()
