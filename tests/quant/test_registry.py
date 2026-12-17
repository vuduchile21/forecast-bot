"""M2 registry fetchers against payloads in each source's documented shape (no network)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from metaculus_bot.quant import registry

AS_OF = datetime(2026, 12, 15, 12, 30, tzinfo=UTC)


class Http:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.calls: list[tuple[str, dict[str, str]]] = []

    def get_bytes(self, url: str, params: Mapping[str, str] | None = None) -> bytes:
        self.calls.append((url, dict(params or {})))
        for key, value in self.routes.items():
            if key in url:
                payload = value(url, dict(params or {})) if callable(value) else value
                return payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        raise registry.SeriesFetchError(f"no route for {url}")


def test_coinbase_keeps_only_closed_candles() -> None:
    day = int(datetime(2026, 12, 15, tzinfo=UTC).timestamp())

    def candles(_url: str, p: dict[str, str]) -> list[list[float]]:
        return [[day - 86400 * k, 1, 1, 1, 100.0 + k, 1] for k in range(5)]  # newest first, today's open

    s = registry.fetch_coinbase(Http({"coinbase": candles}), "BTC-USD", AS_OF, hourly=False)
    assert s.last_time == datetime(2026, 12, 15, tzinfo=UTC), (
        "today's candle has not closed; yesterday's closes at 00:00"
    )
    assert s.last_value == 101.0
    assert s.values.tolist() == [104.0, 103.0, 102.0, 101.0]


def test_argentina_blue_parses_venta_and_drops_old_regime() -> None:
    rows = [{"casa": "blue", "fecha": "2025-01-02", "compra": 1, "venta": 1200}] + [
        {"casa": "blue", "fecha": (date(2026, 12, 1) + timedelta(days=i)).isoformat(), "compra": 1, "venta": 1400 + i}
        for i in range(14)
    ]
    s = registry.fetch_argentina_blue(Http({"argentinadatos": rows}), AS_OF)
    assert s.values[0] == 1400  # 2025-01-02 is outside the 400-day window
    assert s.last_value == 1413


def test_gfz_kp_rounds_to_thirds_and_respects_slot_end() -> None:
    times = [(AS_OF - timedelta(hours=3 * k)).replace(minute=0) for k in range(10, 0, -1)] + [AS_OF.replace(minute=0)]
    payload = {"datetime": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in times], "Kp": [2.333] * 10 + [9.0], "status": []}
    s = registry.fetch_gfz_kp(Http({"kp.gfz": payload}), AS_OF - timedelta(days=2), AS_OF, AS_OF)
    assert 9.0 not in s.values, "a slot still in progress is not observed yet"
    assert s.values[0] == pytest.approx(7 / 3)


def test_treasury_falls_back_to_fred_through_ts_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = pd.date_range("2026-01-01", periods=60, freq="B")
    monkeypatch.setattr(
        registry.ts_fetch, "fetch_series", lambda *a, **k: pd.Series([4.0 + 0.01 * i for i in range(60)], index=idx)
    )
    s = registry.fetch_treasury_par(Http({}), 10, AS_OF)
    assert s.source_url.endswith("DGS10")
    assert s.last_value == pytest.approx(4.59)


def test_treasury_csv_excludes_same_day_values() -> None:
    lines = ["Date,1 Mo,10 Yr"] + [f"{(AS_OF - timedelta(days=k)):%m/%d/%Y},4.0,{4.0 + k / 100}" for k in range(40)]
    s = registry.fetch_treasury_par(Http({"treasury.gov": "\n".join(lines).encode()}), 10, AS_OF)
    assert s.last_time.date() == (AS_OF - timedelta(days=1)).date()


def test_usgs_count_and_geocode_cache() -> None:
    http = Http({"count": {"count": 7}, "nominatim": [{"lat": "61.2181", "lon": "-149.9003"}]})
    kw = {"lat": 1.0, "lon": 2.0, "radius_km": 100.0, "min_mag": 2.5, "start": AS_OF - timedelta(days=1), "end": AS_OF}
    assert registry.fetch_usgs_count(http, **kw) == 7
    registry._GEOCODE_CACHE.clear()
    assert registry.geocode(http, "Anchorage, Alaska") == (61.2181, -149.9003)
    assert registry.geocode(http, "anchorage, alaska ") == (61.2181, -149.9003)
    assert sum(1 for url, _ in http.calls if "nominatim" in url) == 1


def test_launches_count_attempts_not_scrubs() -> None:
    results = [
        {"net": "2026-12-10T01:00:00Z", "status": {"abbrev": "Success"}, "mission": {"orbit": {"abbrev": "LEO"}}},
        {"net": "2026-12-11T01:00:00Z", "status": {"abbrev": "Failure"}, "mission": {"orbit": {"abbrev": "SSO"}}},
        {"net": "2026-12-12T01:00:00Z", "status": {"abbrev": "TBD"}, "mission": {"orbit": {"abbrev": "LEO"}}},
        {"net": "2026-12-13T01:00:00Z", "status": {"abbrev": "Success"}, "mission": {"orbit": {"abbrev": "Sub"}}},
    ]
    times = registry.fetch_launch_times(
        Http({"thespacedevs": {"results": results, "next": None}}), AS_OF - timedelta(days=30), AS_OF, AS_OF
    )
    assert len(times) == 2


def test_a_failed_fetch_raises_the_registry_error() -> None:
    with pytest.raises(registry.SeriesFetchError):
        registry.fetch_argentina_blue(Http({}), AS_OF)
