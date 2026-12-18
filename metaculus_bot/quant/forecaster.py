"""M2 QuantForecaster (03a 5.2 interface, 03b sections 3 and 5): classify, fetch, model, legal payload.

``classify`` is sync and network-free: it parses the question, reads the class's mode from config,
and checks the deterministic half of M3 for conflicts. ``forecast`` fetches the series (in a worker
thread, through the injectable ``HttpClient``), fits the 03b model, and builds a forecast whose
payload is server-legal by construction (binary clipped [0.02, 0.98]; CDFs through the quant core's
legalizer). Any failure raises ``QuantDefer`` with a reason code; the caller (the forecaster's
routing hook) then takes the LLM path. This module never publishes (03c C4).
"""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
from forecasting_tools import BinaryQuestion, MetaculusQuestion, NumericQuestion, ReasonedPrediction
from forecasting_tools.data_models.data_organizer import PredictionTypes
from pandas.tseries.holiday import USFederalHolidayCalendar

from metaculus_bot.m3.checker import QuestionView, ResolutionSpec, check_question, detect_scale_factor
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.numeric.validation import resolve_zero_point
from metaculus_bot.quant import registry
from metaculus_bot.quant.classifier import ParsedQuestion, classify
from metaculus_bot.quant.comment import render_quant_comment
from metaculus_bot.quant.core import (
    MIN_WINDOW_BLOCKS,
    ChangeDist,
    CountDist,
    EmpiricalDist,
    InsufficientCountBlocks,
    binary_threshold_prob,
    cdf_on_grid,
    empirical_window_max,
    fit_change_distribution,
    fit_negbin_counts,
    fit_negbin_window_sums,
)
from metaculus_bot.quant.guards import (
    LEVEL_CLASSES,
    binary_bounds_guard,
    first_failure,
    m3_scale_guard,
    numeric_bounds_guard,
    staleness_guard,
    threshold_scale_guard,
)
from metaculus_bot.quant.routing import QuantMode, class_modes_from_env, mode_for

logger = logging.getLogger(__name__)

QuantRoute = Literal["override", "blend", "shadow", "defer", "none"]

# freshness limit per source (03b section 2): data older than 2x the limit defers
FRESHNESS: dict[str, timedelta] = {
    "cb": timedelta(hours=2),  # hourly candles; daily candles use FRESHNESS_BY_STEP
    "ar": timedelta(days=5),  # 3 business days
    "ust": timedelta(days=5),
    "silso": timedelta(days=2),
    "kp": timedelta(hours=6),
    "usgs": timedelta(hours=1),
    "launch": timedelta(hours=24),
    # widened market series: a daily close is a business day old by construction (a weekend is 3 days)
    "yf": timedelta(days=5),
    "fred": timedelta(days=5),
    "fx": timedelta(days=5),
}
# QA2 bug 3 (chair decision 17): staleness is measured from the last CLOSED candle, so a daily series is up
# to 24 h old by construction. Its limit is one step plus a 2 h grace; 2 h applies to hourly candles only.
FRESHNESS_BY_STEP: dict[tuple[str, timedelta], timedelta] = {
    ("cb", timedelta(days=1)): timedelta(hours=26),
    ("fred", timedelta(days=7)): timedelta(days=10),  # weekly prints (gasoline, 30-year mortgage)
}


def freshness_limit(prefix: str, step: timedelta | None) -> timedelta | None:
    if step is not None and (prefix, step) in FRESHNESS_BY_STEP:
        return FRESHNESS_BY_STEP[(prefix, step)]
    return FRESHNESS.get(prefix)


NO_FETCHER = frozenset({"lbma", "gold", "swpc", "bcb"})
# Chair decision 13: the longest history fetched to build MIN_WINDOW_BLOCKS window-length sums
# (10 years => windows up to ~300 days); a longer window defers.
MAX_COUNT_HISTORY_DAYS: float = 3653.0
MAX_CLOSED_BOUND_MASS = 0.10
_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


class QuantDefer(Exception):  # a routing verdict, not an error class
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class QuantEligibility:
    route: QuantRoute
    series_class: str | None
    source_id: str | None
    reason: str
    parsed: ParsedQuestion | None = None
    mode: QuantMode | None = None
    spec: ResolutionSpec | None = None


@dataclass(frozen=True)
class QuantResult:
    prediction: ReasonedPrediction[PredictionTypes]
    route: QuantRoute
    blend_weight: float
    last_value: float | None
    last_value_ts_utc: str | None
    units: str | None
    resolution_source_url: str | None
    comment_md: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)


def m3_conflict(parsed: ParsedQuestion, spec: ResolutionSpec | None) -> str | None:
    """03c C10: M2 declines quant-only when M3 disagrees on the threshold or the target."""
    if spec is None:
        return None
    for line in spec.conflicts:
        low = line.lower()
        if any(word in low for word in ("threshold", "target", "comparator", "deadline")):
            return "m3_conflict"
    t = spec.primary_threshold
    if parsed.threshold is not None and t is not None:
        m3_value = spec.threshold_in_question_units if spec.threshold_in_question_units is not None else t.number.value
        if not math.isclose(float(m3_value), float(parsed.threshold), rel_tol=1e-6, abs_tol=1e-9):
            return "m3_threshold_mismatch"
        expected: dict[tuple[str | None, bool], str] = {
            ("above", True): ">=",
            ("above", False): ">",
            ("below", True): "<=",
            ("below", False): "<",
        }
        if expected.get((parsed.direction, bool(parsed.inclusive))) != t.comparator:
            return "m3_comparator_mismatch"
    return None


class QuantForecaster:
    def __init__(
        self,
        http: registry.HttpClient | None = None,
        *,
        class_modes: dict[str, QuantMode] | None = None,
        clock: Any = None,
    ) -> None:
        self.http = http or registry.RequestsHttpClient()
        self.class_modes = class_modes if class_modes is not None else class_modes_from_env()
        self._clock = clock or (lambda: datetime.now(UTC))

    # ---------------------------------------------------------------------------------- classify

    def classify(self, question: MetaculusQuestion) -> QuantEligibility:
        try:
            parsed = classify(question, now=self._clock())
        except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a parse error is the LLM path
            return QuantEligibility("none", None, None, f"classify_error:{type(exc).__name__}")
        if parsed is None or parsed.qtype not in ("binary", "numeric", "discrete"):
            return QuantEligibility("none", None, None, "not_a_series_question")
        mode = mode_for(parsed.series_id, parsed.series_class, self.class_modes)
        spec = check_question(QuestionView.from_question(question))
        if mode is QuantMode.DEFER:
            return QuantEligibility(
                "defer", parsed.series_class, parsed.series_id, "class_mode_defer", parsed, mode, spec
            )
        if mode is QuantMode.SHADOW:
            return QuantEligibility(
                "shadow", parsed.series_class, parsed.series_id, "class_in_shadow", parsed, mode, spec
            )
        conflict = m3_conflict(parsed, spec)
        if conflict is not None:
            return QuantEligibility("defer", parsed.series_class, parsed.series_id, conflict, parsed, mode, spec)
        if parsed.confidence == "low":
            return QuantEligibility(
                "defer", parsed.series_class, parsed.series_id, "low_confidence", parsed, mode, spec
            )
        if "resolution_possibly_known" in parsed.flags:
            return QuantEligibility(
                "defer", parsed.series_class, parsed.series_id, "resolution_known", parsed, mode, spec
            )
        route: QuantRoute = "override" if mode is QuantMode.OVERRIDE and parsed.confidence == "high" else "blend"
        return QuantEligibility(
            route, parsed.series_class, parsed.series_id, f"confidence_{parsed.confidence}", parsed, mode, spec
        )

    # ---------------------------------------------------------------------------------- forecast

    async def forecast(self, question: MetaculusQuestion, elig: QuantEligibility, *, deadline_s: float) -> QuantResult:
        if elig.parsed is None:
            raise QuantDefer("not_parsed")
        return await asyncio.wait_for(asyncio.to_thread(self.forecast_sync, question, elig), timeout=deadline_s)

    def forecast_sync(self, question: MetaculusQuestion, elig: QuantEligibility) -> QuantResult:
        parsed = elig.parsed
        assert parsed is not None
        now = self._clock()
        prefix = parsed.prefix
        if prefix in NO_FETCHER:
            raise QuantDefer("no_fetcher")
        fallbacks: list[str] = []
        fit = self._fit(question, parsed, now, fallbacks)
        dist, horizon_days, horizon_steps, series_info = fit

        # freshness and horizon (03b section 5): override needs fresh data and 0.5 <= h <= 30 days
        route: QuantRoute = elig.route
        limit = freshness_limit(prefix, series_info.get("step"))
        stale = series_info.get("staleness")
        if limit is not None and stale is not None:
            if stale > 2 * limit:
                raise QuantDefer("stale_data")
            if stale > limit and route == "override":
                route = "blend"
                fallbacks.append("stale_within_2x_blend")
        if horizon_days <= 0:
            raise QuantDefer("resolution_known")
        if not (0.5 <= horizon_days <= 30) and route == "override":
            route = "blend"
            fallbacks.append("horizon_outside_override_range")
        if isinstance(dist, CountDist) and dist.vmr_capped and route == "override":
            # QA3-m3: the dispersion was capped, so the count tails are too thin to override alone.
            route = "blend"
            fallbacks.append("vmr_capped_blend")

        checklist = elig.spec.to_prompt_block() if elig.spec is not None else None
        fields: dict[str, Any] = {
            "series_class": parsed.series_class,
            "series_id": parsed.series_id,
            "source_url": series_info["source_url"],
            "last_value": series_info["last_value"],
            "units": parsed.units,
            "last_obs_utc": series_info["last_time"],
            "fetched_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_obs": series_info["n_obs"],
            "window_start": series_info["window_start"],
            "window_end": series_info["window_end"],
            "horizon_days": horizon_days,
            "horizon_steps": horizon_steps,
            "model_line": series_info["model_line"],
            "quantiles": {q: float(dist.ppf(q)[0]) for q in _QUANTILES},
            "fallbacks": ", ".join(fallbacks),
        }
        last_value = float(series_info["last_value"])
        guard_value: str | None = None

        if isinstance(question, BinaryQuestion):
            assert parsed.threshold is not None
            assert parsed.direction is not None
            if parsed.series_class in ("price_rw", "fx_rw", "equity_rw", "commodity_rw") and not (
                0.5 * last_value <= parsed.threshold <= 1.5 * last_value
            ):
                raise QuantDefer("threshold_far_from_last_value_units")
            if parsed.series_class == "yield_rw" and abs(parsed.threshold - last_value) > 3.0:
                raise QuantDefer("threshold_far_from_last_value_units")
            p = binary_threshold_prob(
                dist, parsed.threshold, direction=parsed.direction, inclusive=bool(parsed.inclusive), tick=parsed.tick
            )
            cmp_word = {("above", True): ">=", ("above", False): ">", ("below", True): "<=", ("below", False): "<"}[
                (parsed.direction, bool(parsed.inclusive))
            ]
            fields["resolution_reading"] = f"{cmp_word} {parsed.threshold:g} {parsed.units}"
            fields["binary_line"] = f"P(outcome {cmp_word} {parsed.threshold:g}) = {p:.3f} (clipped to [0.02, 0.98])"
            value: Any = p
        elif isinstance(question, NumericQuestion):
            lower, upper = float(question.lower_bound), float(question.upper_bound)
            span = upper - lower
            if not (lower - 2 * span <= last_value <= upper + 2 * span):
                raise QuantDefer("last_value_off_range_units")
            factor = detect_scale_factor(last_value, lower, upper)
            if factor is not None and factor != 1.0:
                raise QuantDefer("scale_mismatch")
            open_lower, open_upper = bool(question.open_lower_bound), bool(question.open_upper_bound)
            below = float(dist.cdf(lower)[0])
            above = 1.0 - float(dist.cdf(upper)[0])
            if (not open_lower and below > MAX_CLOSED_BOUND_MASS) or (not open_upper and above > MAX_CLOSED_BOUND_MASS):
                raise QuantDefer("parse_suspect_mass_past_closed_bound")
            cdf = cdf_on_grid(
                dist,
                lower=lower,
                upper=upper,
                open_lower=open_lower,
                open_upper=open_upper,
                cdf_size=int(question.cdf_size),
                zero_point=resolve_zero_point(question),
            )
            guard_value = numeric_bounds_guard(
                fields["quantiles"], [float(v) for v in cdf], lower=lower, upper=upper, spec=elig.spec
            )
            value = distribution_from_grid_cdf(question, cdf)
            fields["resolution_reading"] = f"value of {parsed.series_id} ({parsed.units})"
        else:
            raise QuantDefer("unsupported_type")

        # QA1-18: the pre-publish guards. A routed (override/blend) forecast that fails one defers to the LLM;
        # a SHADOW one is still saved for scoring, with the verdict beside it for G2.
        if isinstance(question, BinaryQuestion):
            guard_value = first_failure(
                binary_bounds_guard(value),
                threshold_scale_guard(parsed.threshold, last_value, level_series=parsed.series_class in LEVEL_CLASSES),
            )
        guard = first_failure(staleness_guard(prefix, stale, limit), m3_scale_guard(elig.spec), guard_value)
        if guard is not None and route in ("override", "blend"):
            raise QuantDefer(guard)

        reasoning = render_quant_comment(fields, checklist)
        prediction = ReasonedPrediction[PredictionTypes](prediction_value=value, reasoning=reasoning)
        return QuantResult(
            prediction=prediction,
            route=route,
            blend_weight=0.5,
            last_value=last_value,
            last_value_ts_utc=str(series_info["last_time"]),
            units=parsed.units,
            resolution_source_url=str(series_info["source_url"]),
            comment_md=reasoning,
            diagnostics={
                "horizon_days": horizon_days,
                "fallbacks": fallbacks,
                "quantiles": fields["quantiles"],
                "guard": guard or "pass",
            },
        )

    # ---------------------------------------------------------------------------------- models

    def _fit(
        self, question: MetaculusQuestion, parsed: ParsedQuestion, now: datetime, fallbacks: list[str]
    ) -> tuple[ChangeDist | CountDist | EmpiricalDist, float, str, dict[str, Any]]:
        prefix = parsed.prefix
        try:
            if prefix in ("cb", "ar", "ust", "silso", "yf", "fred", "fx"):
                return self._fit_level(parsed, now)
            if prefix == "kp":
                return self._fit_kp(parsed, now)
            if prefix in ("usgs", "launch"):
                return self._fit_counts(parsed, now, fallbacks)
        except registry.SeriesFetchError as exc:
            raise QuantDefer("fetch_failed") from exc
        except ValueError as exc:
            raise QuantDefer(f"model_error:{type(exc).__name__}") from exc
        raise QuantDefer("no_model")

    def _fit_level(self, parsed: ParsedQuestion, now: datetime) -> tuple[ChangeDist, float, str, dict[str, Any]]:
        target = parsed.target_utc
        assert target is not None
        prefix = parsed.prefix
        anchor_window = 1
        if prefix == "cb":
            hourly = target.minute != 0 or target.hour != 0 or (target - now) < timedelta(days=2)
            series = registry.fetch_coinbase(self.http, parsed.series_id.split(":", 1)[1], now, hourly=hourly)
            steps = (target - series.last_time) / series.step
            transform, unit = "log", ("hours" if hourly else "days")
        elif prefix == "ar":
            series = registry.fetch_argentina_blue(self.http, now)
            steps = _busdays(series.last_time, target, us_holidays=False)
            transform, unit = "log", "business days"
        elif prefix == "ust":
            series = registry.fetch_treasury_par(self.http, int(parsed.series_id.split(":")[1]), now)
            steps = _busdays(series.last_time, target, us_holidays=True)
            transform, unit = "level", "business days"
        elif parsed.market is not None:
            series = registry.fetch_market(self.http, parsed.market, now)
            transform = parsed.market.transform
            if parsed.market.calendar == "weekly":
                steps = (target - series.last_time) / series.step
                unit = "weeks"
            else:
                steps = _busdays(series.last_time, target, us_holidays=parsed.market.calendar == "us")
                unit = "business days"
        else:  # silso
            series = registry.fetch_silso_daily(self.http, now)
            steps = (target.date() - series.last_time.date()).days
            transform, unit, anchor_window = "sqrt", "days", 27
        if steps <= 0:
            raise QuantDefer("resolution_known")
        dist = fit_change_distribution(series.values, float(steps), transform=transform, anchor_window=anchor_window)
        horizon_days = (target - now).total_seconds() / 86400.0
        model_line = (
            f"Centre: {'trailing 27-day mean (sqrt space)' if anchor_window > 1 else 'last value'}, no drift; "
            f"spread: empirical {max(1, round(steps))}-step changes blended {dist.w_emp:.0%} with Student-t(df=4), "
            f"EWMA vol (lambda=0.94), {transform} transform"
        )
        return dist, horizon_days, f"{steps:.2f} {unit}", _info(series, now, model_line)

    def _fit_kp(self, parsed: ParsedQuestion, now: datetime) -> tuple[EmpiricalDist, float, str, dict[str, Any]]:
        ws, we = parsed.window_start_utc, parsed.window_end_utc
        assert ws is not None
        assert we is not None
        series = registry.fetch_gfz_kp(self.http, now - timedelta(days=3 * 365), now, now)
        start = max(ws, now)
        slots = math.ceil((we - start).total_seconds() / 10800.0)
        if slots <= 0:
            raise QuantDefer("resolution_known")
        observed = [v for t, v in zip(series.times, series.values, strict=True) if ws <= t < we]
        dist = empirical_window_max(series.values, slots, observed_max=max(observed) if observed else None)
        model_line = (
            f"empirical {slots}-slot window max: 0.7 x 3-year history + 0.3 x last 81 days, floored at the max so far"
        )
        return dist, (we - now).total_seconds() / 86400.0, f"{slots} 3-hour slots", _info(series, now, model_line)

    def _fit_counts(
        self, parsed: ParsedQuestion, now: datetime, fallbacks: list[str]
    ) -> tuple[CountDist, float, str, dict[str, Any]]:
        ws, we = parsed.window_start_utc, parsed.window_end_utc
        assert ws is not None
        assert we is not None
        start = max(ws, now)
        remaining_days = (we - start).total_seconds() / 86400.0
        if remaining_days <= 0:
            raise QuantDefer("resolution_known")
        # Chair decision 13 (QA3-M1): a window longer than 365/8 days needs MIN_WINDOW_BLOCKS
        # non-overlapping window-length sums, so the history is stretched to cover them (or the class defers).
        long_window = int(365 // remaining_days) < 8
        hist_days = 365.0
        if long_window:
            hist_days = max(365.0, float(np.ceil(MIN_WINDOW_BLOCKS * round(remaining_days))))
            if hist_days > MAX_COUNT_HISTORY_DAYS:
                raise QuantDefer("count_window_too_long")
        hist_start = now - timedelta(days=hist_days)
        if parsed.prefix == "usgs":
            loc = parsed.location
            if loc is None:
                raise QuantDefer("no_location")
            lat, lon = (
                (loc.lat, loc.lon)
                if loc.lat is not None and loc.lon is not None
                else registry.geocode(self.http, loc.place or "")
            )
            kw = {"lat": lat, "lon": lon, "radius_km": loc.radius_km, "min_mag": loc.min_magnitude}
            events = registry.fetch_usgs_event_times(self.http, start=hist_start, end=now, **kw)
            observed = registry.fetch_usgs_count(self.http, start=ws, end=now, **kw) if now > ws else 0
            source = registry.USGS_QUERY
        else:
            events = registry.fetch_launch_times(self.http, hist_start, now, now, scope=parsed.launch_scope)
            observed = sum(1 for t in events if ws <= t <= now)
            source = registry.LL2_LAUNCHES
        times = np.array(sorted((t - hist_start).total_seconds() / 86400.0 for t in events))
        if times.size == 0:
            # QA3-m4: no event in the whole history is not a zero rate; a point mass would claim it is.
            raise QuantDefer("no_history_events")
        if not long_window:
            n_blocks = int(365 // remaining_days)
            edges = hist_days - remaining_days * np.arange(n_blocks, -1, -1)
            blocks = np.histogram(times, bins=edges)[0]
            per_block_365 = float(np.mean(blocks))
            if parsed.prefix == "usgs":
                recent_rate = float(np.sum(times >= hist_days - 30.0)) / 30.0 * remaining_days
                rate = max(per_block_365, recent_rate)
            else:  # launches trend up: last-90-day cadence, 365-day dispersion
                rate = float(np.sum(times >= hist_days - 90.0)) / 90.0 * remaining_days
            dist = fit_negbin_counts(blocks, scale=1.0, observed_so_far=observed, rate_override=rate)
            blocks_line = "365 days of window-length blocks"
        else:
            daily = np.histogram(times, bins=np.arange(0.0, hist_days + 1.0, 1.0))[0]
            last_year_rate = float(np.sum(times >= hist_days - 365.0)) / 365.0
            if parsed.prefix == "usgs":
                rate_per_day = max(last_year_rate, float(np.sum(times >= hist_days - 30.0)) / 30.0)
            else:
                rate_per_day = float(np.sum(times >= hist_days - 90.0)) / 90.0
            try:
                dist = fit_negbin_window_sums(
                    daily, remaining_days, observed_so_far=observed, rate_per_unit=rate_per_day
                )
            except InsufficientCountBlocks as exc:
                raise QuantDefer("count_dispersion_blocks") from exc
            fallbacks.append("window_sum_blocks")
            blocks_line = f"{int(hist_days)} days of non-overlapping window-length sums"
        model_line = (
            f"{'Poisson' if dist.is_poisson else 'negative binomial'} by method of moments on {blocks_line}; "
            f"mean {dist.mean:.2f} + {observed} already observed"
        )
        info = {
            "source_url": source,
            "last_value": float(observed),  # events already observed inside the window
            "last_time": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_obs": int(times.size),
            "window_start": hist_start.date().isoformat(),
            "window_end": now.date().isoformat(),
            "staleness": None,
            "model_line": model_line,
        }
        return dist, (we - now).total_seconds() / 86400.0, f"{remaining_days:.1f} days", info


def _info(series: registry.Series, now: datetime, model_line: str) -> dict[str, Any]:
    return {
        "source_url": series.source_url,
        "last_value": series.last_value,
        "last_time": series.last_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_obs": len(series.values),
        "window_start": series.times[0].date().isoformat(),
        "window_end": series.times[-1].date().isoformat(),
        "staleness": now - series.last_time,
        "step": series.step,
        "model_line": model_line,
    }


_US_HOLIDAYS = USFederalHolidayCalendar()


def _busdays(last: datetime, target: datetime, *, us_holidays: bool) -> float:
    start = datetime(last.year, last.month, last.day)  # noqa: DTZ001  # pandas' calendar takes naive dates
    end = datetime(target.year, target.month, target.day) + timedelta(days=1)  # noqa: DTZ001
    holidays = _US_HOLIDAYS.holidays(start=start, end=end).date.tolist() if us_holidays else []
    return float(np.busday_count(last.date(), target.date(), holidays=holidays))


__all__ = ["QuantDefer", "QuantEligibility", "QuantForecaster", "QuantResult", "m3_conflict"]
