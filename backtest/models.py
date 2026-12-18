"""Quant forecasts for the G2 replay: guarded data in, a core distribution and the posted object out.

All math is ``quant/core.py`` with the frozen parameters of 03b section 3. This module only picks
the series, its transform, the horizon in native steps and the windows, per 03b sections 2-3.
No LLM adjustment (03b section 6: "the adjustment is off").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from typing import Protocol

import numpy as np

from ._core import core
from ._core import patterns as sp
from .classifier import Parse
from .leakguard import Obs
from .sources import GuardedFetcher, HttpError


class Defer(Exception):
    """The quant path declines this question (live it would go to the LLM)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class QuantDist(Protocol):
    """What the replay reads off a quant/core.py distribution (ChangeDist, CountDist, EmpiricalDist)."""

    def cdf(self, x: np.ndarray | float, /) -> np.ndarray: ...

    def ppf(self, q: np.ndarray | float, /) -> np.ndarray: ...


@dataclass
class QuantForecast:
    dist: QuantDist
    family: str
    series_id: str
    h: float | None = None
    last_value: float | None = None
    last_time: datetime | None = None
    n_obs: int = 0
    transform: str | None = None
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# Calendars
# ---------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _ny_holidays() -> frozenset[date]:
    from pandas.tseries.holiday import USFederalHolidayCalendar

    hol = USFederalHolidayCalendar().holidays(start=datetime(2000, 1, 1), end=datetime(2035, 12, 31))
    return frozenset(d.date() for d in hol)


def business_days_between(last: date, target: date, *, ny: bool) -> int:
    """Business days in (last, target]. NY federal calendar for UST; weekdays otherwise (03b 3.1)."""
    n = 0
    d = last + timedelta(days=1)
    hol = _ny_holidays() if ny else frozenset()
    while d <= target:
        if d.weekday() < 5 and d not in hol:
            n += 1
        d += timedelta(days=1)
    return n


# ---------------------------------------------------------------------------------------------
# Freshness (03b section 2), in hours; stale beyond 2x the limit -> defer
# ---------------------------------------------------------------------------------------------

FRESH_HOURS = {
    "crypto_d": 24 + 2,
    "crypto_h": 1 + 2,
    "gold": 5 * 24,
    "ar_blue": 5 * 24,
    "ust": 5 * 24,
    "sunspot": 2 * 24 + 24,
    "kp": 6.0 + 3,
    # widened market classes: daily closes are a business day old by construction (a weekend is 3 days)
    "equity": 5 * 24,
    "commodity": 5 * 24,
    "rates": 5 * 24,
    "fx": 5 * 24,
    "weekly": 10 * 24,
}


def _freshness(fc: QuantForecast, key: str, as_of: datetime) -> None:
    if fc.last_time is None:
        return
    age_h = (as_of - fc.last_time).total_seconds() / 3600
    lim = FRESH_HOURS[key]
    if age_h > 2 * lim:
        raise Defer("stale", f"last point {age_h:.1f} h old (limit {lim} h)")
    if age_h > lim:
        fc.notes.append(f"stale_blend: last point {age_h:.1f} h old (live: blend, not override)")


# ---------------------------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------------------------


def _need(obs: list[Obs], n: int, what: str) -> None:
    if len(obs) < n:
        raise Defer("no_data", f"{what}: {len(obs)} points before the cutoff")


def _change_forecast(obs: list[Obs], h: float, *, transform: str, anchor: int, family: str, sid: str) -> QuantForecast:
    _need(obs, 40, sid)
    if h <= 0:
        raise Defer("already_published", f"target value is at or before the last point (h={h:.3f})")
    vals = np.array([o.value for o in obs], dtype=float)
    dist = core.fit_change_distribution(vals, h, transform=transform, anchor_window=anchor)
    return QuantForecast(
        dist,
        family,
        sid,
        h=h,
        last_value=float(vals[-1]),
        last_time=obs[-1].available_at,
        n_obs=len(obs),
        transform=transform,
    )


def _crypto(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    assert p.target is not None and p.series_id
    product = p.series_id.split(":")[1]
    hourly = p.hourly or (p.target - as_of) < timedelta(days=2)
    g = 3600 if hourly else 86400
    lookback = timedelta(hours=2160) if hourly else timedelta(days=1095)
    obs = f.series("coinbase", lookback, product=product, granularity=g)
    _need(obs, 40, "coinbase")
    # a value's time is its candle close (= available_at)
    h = (p.target - obs[-1].available_at).total_seconds() / g
    fc = _change_forecast(obs, h, transform="log", anchor=1, family="crypto", sid=p.series_id)
    fc.last_time = obs[-1].available_at
    _freshness(fc, "crypto_h" if hourly else "crypto_d", as_of)
    return fc


def _bday_series(
    f: GuardedFetcher,
    p: Parse,
    as_of: datetime,
    *,
    source: str,
    lookback_days: int,
    transform: str,
    family: str,
    ny: bool,
    **kw,
) -> QuantForecast:
    assert p.target is not None and p.series_id
    obs = f.series(source, timedelta(days=lookback_days), **kw)
    _need(obs, 40, source)
    last_d = obs[-1].t.astimezone(UTC).date()
    h = business_days_between(last_d, p.target.date(), ny=ny)
    fc = _change_forecast(obs, float(h), transform=transform, anchor=1, family=family, sid=p.series_id)
    _freshness(fc, family, as_of)
    return fc


def filter_launches(obs: list[Obs], scope) -> list[Obs]:
    """Keep the launches a question counts (provider, rocket family, site); scope None or 'all' keeps every one."""
    if scope is None or scope.label == "all":
        return obs
    return [
        o
        for o in obs
        if sp.launch_matches(
            scope,
            (o.meta or {}).get("provider", ""),
            (o.meta or {}).get("rocket", ""),
            (o.meta or {}).get("location", ""),
        )
    ]


def _ust(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    assert p.series_id
    tenor = int(p.series_id.split(":")[1])
    try:
        fc = _bday_series(
            f,
            p,
            as_of,
            source="treasury_par",
            lookback_days=1830,
            transform="level",
            family="ust",
            ny=True,
            tenor=tenor,
        )
    except (Defer, HttpError) as e:
        if isinstance(e, Defer) and e.reason != "no_data":
            raise
        fc = _bday_series(
            f,
            p,
            as_of,
            source="fred",
            lookback_days=1830,
            transform="level",
            family="ust",
            ny=True,
            series_id=f"DGS{tenor}",
        )
        fc.notes.append("source: FRED DGS fallback (ALFRED vintage = as_of)")
    return fc


MARKET_SOURCES = {"yf": "yahoo", "fred": "fredgraph", "fx": "frankfurter"}


def market_kwargs(prefix: str, symbol: str) -> dict:
    return {"yf": {"symbol": symbol}, "fred": {"series_id": symbol}, "fx": {"pair": symbol}}[prefix]


def _market(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    """yf:/fred:/fx: series (03b 3.1, anchored empirical x EWMA x t4): log for prices and FX, level for rates."""
    ms = p.market
    assert isinstance(ms, sp.MarketSeries) and p.target is not None
    if ms.calendar == "weekly":
        obs = f.series(MARKET_SOURCES[ms.prefix], timedelta(days=7 * 260), **market_kwargs(ms.prefix, ms.symbol))
        _need(obs, 40, ms.series_id)
        h = (p.target.date() - obs[-1].t.date()).days / 7.0
        fc = _change_forecast(obs, h, transform=ms.transform, anchor=1, family=ms.family, sid=ms.series_id)
        _freshness(fc, "weekly", as_of)
        return fc
    return _bday_series(
        f,
        p,
        as_of,
        source=MARKET_SOURCES[ms.prefix],
        lookback_days=1830,
        transform=ms.transform,
        family=ms.family,
        ny=ms.calendar == "us",
        **market_kwargs(ms.prefix, ms.symbol),
    )


def _sunspot(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    assert p.target is not None and p.series_id
    source = "noaa_ssn" if p.series_id == "swpc:ssn" else "silso_daily"
    obs = f.series(source, timedelta(days=1095))
    _need(obs, 60, source)
    h = float((p.target.date() - obs[-1].t.date()).days)
    fc = _change_forecast(obs, h, transform="sqrt", anchor=27, family="sunspot", sid=p.series_id)
    _freshness(fc, "sunspot", as_of)
    return fc


SLOT = timedelta(hours=3)


def _kp(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    assert p.window is not None
    w0, w1 = p.window
    if w1 <= as_of:
        raise Defer("already_published", "window ended before the open time")
    obs = f.series("gfz_kp", max(timedelta(days=1096), as_of - w0 + timedelta(days=1)))
    _need(obs, 8 * 200, "gfz_kp")
    in_win = [o for o in obs if o.t >= w0]
    observed_max = max((o.value for o in in_win), default=None)
    nxt = max(w0, obs[-1].t + SLOT)
    remaining = 0
    s = w0
    while s < w1:
        if s >= nxt:
            remaining += 1
        s += SLOT
    if remaining == 0:
        raise Defer("already_published", "every slot of the window is observed")
    vals = np.array([o.value for o in obs], dtype=float)
    dist = core.empirical_window_max(vals, remaining, observed_max=observed_max)
    fc = QuantForecast(
        dist,
        "kp",
        "kp:max",
        h=float(remaining),
        last_value=float(vals[-1]),
        last_time=obs[-1].available_at,
        n_obs=len(obs),
    )
    if p.kp_source == "swpc":
        fc.notes.append("resolution source NOAA SWPC; history from GFZ (NOAA product covers only ~7 days)")
    _freshness(fc, "kp", as_of)
    return fc


def daily_counts(obs: list[Obs], end: datetime, days: int) -> np.ndarray:
    """Counts per day in [end - days, end), oldest first."""
    out = np.zeros(days, dtype=float)
    for o in obs:
        k = int((end - o.t).total_seconds() // 86400)
        if 0 <= k < days:
            out[days - 1 - k] += 1
    return out


def count_dist(daily: np.ndarray, L: float, *, observed: int, recent_days: int, recent_mode: str):
    """NB per 03b 3.2 on L-day blocks of the daily history (newest block ends at the cutoff).

    recent_mode 'max' (USGS: m = max(m_365, m_30)) or 'rate' (launches: m = 90-day rate x L).
    """
    if not np.any(daily):
        raise Defer("no_history_events", "no event in the history window (QA3-m4)")
    Lb = max(1, int(round(L)))
    nb = daily.size // Lb
    recent_rate = daily[-recent_days:].sum() / recent_days  # per day
    if int(365 // L) >= 8:
        nb = min(nb, int(365 // Lb))  # window-length blocks over the last 365 days (03b 3.2)
        blocks = daily[daily.size - nb * Lb :].reshape(nb, Lb).sum(axis=1)
        m_hist = blocks.mean()
        rate = max(m_hist, recent_rate * Lb) if recent_mode == "max" else recent_rate * Lb
        return core.fit_negbin_counts(blocks, scale=L / Lb, observed_so_far=observed, rate_override=rate)
    # Chair decision 13 (QA3-M1): a window longer than 365/8 days takes its dispersion from >= 12
    # non-overlapping window-length sums of the (longer) history; with fewer, the class defers.
    year = daily[-365:]
    rate = max(year.mean(), recent_rate) if recent_mode == "max" else recent_rate
    try:
        return core.fit_negbin_window_sums(daily, L, observed_so_far=observed, rate_per_unit=rate)
    except core.InsufficientCountBlocks as e:
        raise Defer("count_dispersion_blocks", str(e)) from e


def count_history_days(L: float) -> int:
    """History needed for a count window of L days: 365, or MIN_WINDOW_BLOCKS windows when L > 365/8."""
    if int(365 // L) >= 8:
        return 365
    return max(365, core.MIN_WINDOW_BLOCKS * max(1, int(round(L))))


def _counts(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    assert p.window is not None and p.series_id
    w0, w1 = p.window
    if w1 <= as_of:
        raise Defer("already_published", "window ended before the open time")
    L = (w1 - max(w0, as_of)).total_seconds() / 86400
    hist_days = count_history_days(L)
    look = max(timedelta(days=hist_days), as_of - w0 + timedelta(days=1))
    if p.series_id == "usgs:count":
        loc = p.location
        assert loc is not None
        obs = f.series("usgs", look, lat=loc.lat, lon=loc.lon, radius_km=loc.radius_km, min_mag=loc.min_magnitude)
        mode, recent, fam = "max", 30, "usgs_count"
    else:
        obs = filter_launches(f.series("ll2_launches", look), p.launch)
        _need(obs, 20, f"ll2_launches[{p.launch.label if p.launch else 'all'}]")
        mode, recent, fam = "rate", 90, "launches"
    observed = sum(1 for o in obs if o.t >= w0)
    daily = daily_counts(obs, as_of, hist_days)
    dist = count_dist(daily, L, observed=observed, recent_days=recent, recent_mode=mode)
    return QuantForecast(dist, fam, p.series_id, h=L, last_value=float(observed), last_time=as_of, n_obs=len(obs))


def changedist_from_samples(center: float, scale: float, samples: np.ndarray, transform: str = "level"):
    """A core.ChangeDist from standardized samples (IPCA surprises), with core's frozen mixture rules."""
    s = np.sort(samples - np.median(samples))
    n = int(s.size)
    w = core._empirical_weight(n)
    if n >= core.MIN_WINDOWS:
        q25, q75 = np.quantile(s, [0.25, 0.75])
        iqr = float(q75 - q25)
        t_scale = max(iqr, 1e-6) / (2 * core.T_Q75)
        bw = max(0.9 * min(float(np.std(s, ddof=1)), iqr / 1.34) * n ** (-0.2), 1e-3)
    else:
        t_scale, bw = core.NORMAL_IQR / (2 * core.T_Q75), 1.0
    return core.ChangeDist(
        center=center,
        sigma_h=scale,
        transform=transform,
        emp=s if w > 0 else np.array([]),
        w_emp=w,
        t_scale=t_scale,
        bandwidth=bw,
        n_windows=n,
    )


def _month_add(d: date, k: int) -> date:
    y, m = divmod(d.month - 1 + k, 12)
    return date(d.year + y, m + 1, 1)


def _ipca(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    assert p.period is not None
    actual = f.series("bcb_ipca", timedelta(days=365 * 4))
    by_ref = {o.meta["ref"]: o.value for o in actual if o.meta}
    if p.period.isoformat() in by_ref:
        raise Defer("already_published", "the reference month's IPCA was released before the open time")
    cons = f.series("bcb_focus_ipca", timedelta(days=400), ref_month=p.period)
    if not cons:
        raise Defer("no_data", "no Focus consensus for the reference month before the cutoff")
    center, sd_latest = cons[-1].value, float((cons[-1].meta or {}).get("sd") or 0.0)
    errs = []
    for k in range(1, 37):
        m = _month_add(p.period, -k)
        if m.isoformat() not in by_ref:
            continue
        cutoff_m = datetime(*(_month_add(m, 1).timetuple()[:2]), 5, tzinfo=UTC)
        rows = [o for o in f.series("bcb_focus_ipca", timedelta(days=500), ref_month=m) if o.t <= cutoff_m]
        if rows:
            errs.append(by_ref[m.isoformat()] - rows[-1].value)
    if len(errs) < 6:
        raise Defer("no_data", f"only {len(errs)} consensus/actual pairs")
    e = np.array(errs)
    sd = float(np.std(e, ddof=1))
    dist = changedist_from_samples(center, max(sd, sd_latest), e / sd)
    return QuantForecast(
        dist,
        "ipca",
        "bcb:ipca",
        h=1.0,
        last_value=center,
        last_time=cons[-1].available_at,
        n_obs=len(errs),
        transform="level",
    )


def build_forecast(f: GuardedFetcher, p: Parse, as_of: datetime) -> QuantForecast:
    pre = p.prefix
    if p.path_word:
        # 03b 3.1 forecasts one date's value; a max/min/touch question is a different quantity (v2)
        raise Defer("path_dependent", p.path_word)
    try:
        if pre in MARKET_SOURCES:
            return _market(f, p, as_of)
        if pre == "cb":
            return _crypto(f, p, as_of)
        if p.series_id == "lbma:gold_pm":
            return _bday_series(
                f, p, as_of, source="lbma_gold_pm", lookback_days=1830, transform="log", family="gold", ny=False
            )
        if p.series_id == "gold:spot":
            # 03b registry gold proxy: Yahoo GC=F front-month futures (confidence stays medium: a proxy)
            fc = _bday_series(
                f, p, as_of, source="yahoo", lookback_days=1830, transform="log", family="gold", ny=True, symbol="GC=F"
            )
            fc.notes.append("source: GC=F front-month futures as the gold spot proxy")
            return fc
        if pre == "ar":
            return _bday_series(
                f,
                p,
                as_of,
                source="argentinadatos_blue",
                lookback_days=400,
                transform="log",
                family="ar_blue",
                ny=False,
            )
        if pre == "ust":
            return _ust(f, p, as_of)
        if pre in ("silso", "swpc"):
            return _sunspot(f, p, as_of)
        if pre == "kp":
            return _kp(f, p, as_of)
        if pre in ("usgs", "launch"):
            return _counts(f, p, as_of)
        if pre == "bcb":
            return _ipca(f, p, as_of)
    except HttpError as e:
        raise Defer("fetch_failed", str(e)) from e
    except ValueError as e:
        raise Defer("model_error", str(e)) from e
    raise Defer("no_model", str(p.series_id))


# ---------------------------------------------------------------------------------------------
# The posted object, with the 03b backstops
# ---------------------------------------------------------------------------------------------


def grid_zero_point(zero_point_raw, range_min: float) -> float | None:
    """nostream performance_analysis/scaling.grid_zero_point."""
    if zero_point_raw is None:
        return None
    zp = float(zero_point_raw)
    if zp == 0.0:
        return 0.0 if range_min > 0 else None
    if zp == float(range_min):
        # QA3-m7: the geometric axis ratio divides by (range_min - zp); the bot's resolve_zero_point
        # falls back to a linear axis for this shape, so the replay does too.
        return None
    return zp


def cdf_size(q: dict) -> int:
    sc = q.get("scaling") or {}
    cr = sc.get("continuous_range")
    if cr:
        return len(cr)
    if q.get("type") == "discrete" and q.get("inbound_outcome_count"):
        return int(q["inbound_outcome_count"]) + 1
    return 201


PRICE_FAMILIES = {"crypto", "gold", "ar_blue", "equity", "commodity", "fx"}
PP_FAMILIES = {"ust", "ipca", "rates"}
COUNT_FAMILIES = {"launches", "usgs_count"}


def to_posted(fc: QuantForecast, p: Parse, q: dict) -> float | list[float]:
    """Binary -> P(yes); numeric/discrete -> the server-legal continuous_cdf on the question's grid."""
    dist = fc.dist
    if q["type"] == "binary":
        if p.threshold is None or p.direction is None:
            raise Defer("threshold_missing")
        thr = p.threshold
        if fc.last_value and fc.family in PRICE_FAMILIES and not (0.5 * fc.last_value <= thr <= 1.5 * fc.last_value):
            raise Defer("units", f"threshold {thr} vs last {fc.last_value}")
        if fc.last_value is not None and fc.family in PP_FAMILIES and abs(thr - fc.last_value) > 3:
            raise Defer("units", f"threshold {thr} vs last {fc.last_value}")
        return core.binary_threshold_prob(dist, thr, direction=p.direction, inclusive=bool(p.inclusive), tick=p.tick)
    sc = q.get("scaling") or {}
    lo, hi = float(sc["range_min"]), float(sc["range_max"])
    R = hi - lo
    if fc.last_value is not None and fc.family in PRICE_FAMILIES | PP_FAMILIES | {"sunspot"}:
        if not (lo - 2 * R <= fc.last_value <= hi + 2 * R):
            raise Defer("units", f"last value {fc.last_value} far outside [{lo}, {hi}]")
    if fc.family in COUNT_FAMILIES:
        # The 03b 1.3 units backstop for counts (the live forecaster applies it to every numeric): a count
        # whose median lies far outside the question's range counts something else (a cumulative total, a
        # filtered subset, a stock of objects). The first G2 run scored such a launch question at -256 points.
        med = float(dist.ppf(np.array([0.5]))[0])
        if not (lo - 2 * R <= med <= hi + 2 * R):
            raise Defer("units", f"count median {med:g} far outside [{lo}, {hi}]: scope mismatch")
    ol, ou = bool(q.get("open_lower_bound")), bool(q.get("open_upper_bound"))
    past = (0.0 if ol else float(dist.cdf(lo)[0])) + (0.0 if ou else 1.0 - float(dist.cdf(hi)[0]))
    if past > 0.10:
        raise Defer("parse_suspect", f"{past:.0%} of the model mass lies past a closed bound")
    return core.cdf_on_grid(
        dist,
        lower=lo,
        upper=hi,
        open_lower=ol,
        open_upper=ou,
        cdf_size=cdf_size(q),
        zero_point=grid_zero_point(sc.get("zero_point"), lo),
    )


def interval(dist, lo_q: float, hi_q: float) -> tuple[float, float]:
    a, b = dist.ppf(np.array([lo_q, hi_q]))
    return float(a), float(b)


def is_finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
