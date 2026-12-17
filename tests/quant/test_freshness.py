"""QA2 bug 3 (chair decision 17): daily Coinbase candles are fresh for one step plus a 2 h grace (26 h).

Staleness is measured from the last CLOSED candle, so a daily series is up to 24 h old by construction. With
the old 2 h limit an overridden cb class deferred 20 hours a day.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from metaculus_bot.quant.forecaster import QuantDefer, QuantForecaster, freshness_limit
from metaculus_bot.quant.routing import QuantMode
from tests.quant.test_quant_e2e import NOW, FakeHttp, _btc_binary


def test_daily_cb_limit_is_26h_and_hourly_stays_2h() -> None:
    assert freshness_limit("cb", timedelta(days=1)) == timedelta(hours=26)
    assert freshness_limit("cb", timedelta(hours=1)) == timedelta(hours=2)
    assert freshness_limit("ust", timedelta(days=1)) == timedelta(days=5)


def test_a_daily_series_between_one_and_two_limits_blends() -> None:
    later = NOW.replace(hour=0) + timedelta(days=2, hours=4)  # 28 h old: stale but within 2 x 26 h
    qf = QuantForecaster(FakeHttp(), class_modes={"cb": QuantMode.OVERRIDE}, clock=lambda: later)
    q = _btc_binary(7903)
    result = qf.forecast_sync(q, qf.classify(q))
    assert result.route == "blend"
    assert "stale_within_2x_blend" in result.diagnostics["fallbacks"]


@pytest.mark.parametrize("hour", [0, 3, 6, 12, 18, 23])
def test_a_daily_btc_override_holds_at_every_hour_of_the_day(hour: int) -> None:
    clock = NOW.replace(hour=hour, minute=30)  # the last closed daily candle is hour:30 old
    qf = QuantForecaster(FakeHttp(), class_modes={"cb": QuantMode.OVERRIDE}, clock=lambda: clock)
    q = _btc_binary(7901)
    elig = qf.classify(q)
    assert elig.route == "override"
    result = qf.forecast_sync(q, elig)
    assert result.route == "override"
    assert "stale_within_2x_blend" not in result.diagnostics["fallbacks"]


def test_a_daily_series_past_twice_the_limit_still_defers() -> None:
    # The fake's newest candle closes at 00:00 the day after NOW; three days later it is 56 h old > 2 x 26 h.
    later = NOW.replace(hour=0) + timedelta(days=3, hours=8)
    qf = QuantForecaster(FakeHttp(), class_modes={"cb": QuantMode.OVERRIDE}, clock=lambda: later)
    q = _btc_binary(7902)
    elig = qf.classify(q)
    with pytest.raises(QuantDefer, match="stale"):
        qf.forecast_sync(q, elig)
