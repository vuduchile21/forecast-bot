# pyright: reportOptionalMemberAccess=false, reportArgumentType=false, reportMissingImports=false, reportAttributeAccessIssue=false
# (the panel's test file, moved unchanged: it exercises Optional returns and list-for-array arguments on purpose)
"""Tests for the M3 resolution-criteria checker: tricky criteria strings plus the downstream helpers."""

from __future__ import annotations

import asyncio
import json
import math
from datetime import UTC, datetime

import pytest

from metaculus_bot.m3.checker import (
    QuestionView,
    ResolutionSpec,
    check_numeric_forecast,
    check_question,
    detect_scale_factor,
    extract_thresholds,
    merge_llm_reply,
    parse_llm_reply,
    parse_numbers,
    render_llm_prompt,
    run_checker,
    threshold_probability,
    unit_scale,
)

OPEN = datetime(2026, 12, 10, 14, 0, tzinfo=UTC)


def q(criteria: str, title: str = "Question?", **kw) -> ResolutionSpec:
    return check_question(QuestionView(title=title, resolution_criteria=criteria, open_time=OPEN, **kw))


def iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# --- 1-6: thresholds and inclusivity ------------------------------------------------------------


def test_at_or_above_is_inclusive_and_not_read_as_above():
    s = q("Resolves Yes if the unemployment rate is at or above 4.5% in the December report.")
    t = s.primary_threshold
    assert t is not None and t.comparator == ">=" and t.number.number == 4.5 and t.number.unit == "%"


def test_postfix_or_higher_is_inclusive():
    s = q("This question resolves Yes if CPI inflation prints 3% or higher.")
    assert s.primary_threshold.comparator == ">="


def test_exceeds_is_strict():
    s = q("Resolves Yes if Bitcoin's closing price exceeds $100,000.")
    t = s.primary_threshold
    assert t.comparator == ">" and t.number.value == 100_000 and t.number.unit == "USD"


def test_does_not_exceed_is_at_most():
    s = q("Resolves Yes if the 10-year yield does not exceed 3.0% on the resolution date.")
    assert s.primary_threshold.comparator == "<="


def test_title_vs_criteria_inclusivity_conflict_criteria_govern():
    s = q(
        "Resolves Yes if the reported rate is at least 5%.",
        title="Will the rate be above 5% in January?",
    )
    assert s.primary_threshold.comparator == ">="
    assert s.primary_threshold.source_field == "resolution_criteria"
    assert any("criteria govern" in c for c in s.conflicts)


def test_comparator_does_not_jump_over_a_duration():
    s = q("The reading must be less than 30 days old and above 2.5 on the resolution date.")
    assert s.primary_threshold.comparator == ">"
    assert s.primary_threshold.number.number == 2.5


def test_basis_points_threshold_and_note():
    s = q("Resolves Yes if the Fed cuts by at least 25 basis points by the end of 2026.")
    assert s.primary_threshold.number.unit == "bps"
    assert any("0.25 percentage points" in w for w in s.warnings)
    assert iso(s.target_utc) == "2026-12-31T23:59:59Z"


def test_percentage_points_vs_percent_flag():
    s = q(
        "Resolves Yes if the rate rises by more than 0.5 percentage points.",
        question_type="numeric",
        unit_of_measure="%",
    )
    assert s.primary_threshold.number.unit == "pp"
    assert any("percentage POINTS" in w for w in s.warnings)


# --- 7-9: units and scale -----------------------------------------------------------------------


def test_trillions_threshold_converted_to_question_units_in_billions():
    s = q(
        "Resolves Yes if nominal GDP exceeds $30 trillion in the advance estimate.",
        question_type="binary",
        unit_of_measure="billions of USD",
    )
    assert s.primary_threshold.number.value == 30e12
    assert s.question_unit_scale == 1e9
    assert s.threshold_in_question_units == pytest.approx(30_000)
    assert s.data_vintage == "first_release"


def test_reported_in_millions_scales_a_bare_threshold():
    s = q(
        "Revenue, as reported in millions of dollars in the 10-Q, must be at or above 1,500.",
        question_type="binary",
        unit_of_measure="USD",
    )
    assert s.reported_scale == 1e6
    assert s.threshold_in_question_units == pytest.approx(1.5e9)
    assert any("reported in units of x1,000,000" in w for w in s.warnings)
    assert any("convert before forecasting" in w for w in s.warnings)


def test_number_suffixes_and_metres_are_not_millions():
    nums = parse_numbers("about 12k units, $4.2B in sales, and a 5 m wall")
    values = [(n.raw, n.value) for n in nums]
    assert ("12k", 12_000) in values
    assert ("$4.2B", 4.2e9) in values
    assert any(n.number == 5 and n.scale == 1 for n in nums)


def test_years_and_day_of_month_are_not_thresholds():
    ts = extract_thresholds(
        "Resolves Yes if exports are above 2,000 tonnes by December 31, 2026.", "resolution_criteria"
    )
    assert len(ts) == 1 and ts[0].number.value == 2000


# --- 10-16: dates, timezones, inclusive edges ---------------------------------------------------


def test_et_in_winter_is_utc_minus_5_end_of_year_rollover():
    s = q("Resolves Yes if the value is at or above 4.5% at 11:59 PM ET on December 31, 2026.")
    assert iso(s.target_utc) == "2027-01-01T04:59:00Z"
    assert s.tz_assumed is False and s.target_inclusive is True


def test_et_in_summer_is_utc_minus_4():
    s = q("Resolves Yes if the closing price on July 4, 2026 at 5:00 PM ET exceeds $100,000.")
    assert iso(s.target_utc) == "2026-07-04T21:00:00Z"


def test_est_stated_in_summer_is_flagged():
    s = q("Resolves Yes if it occurs before 11:59 p.m. EST on July 10, 2026.")
    assert iso(s.target_utc) == "2026-07-11T03:59:00Z"
    assert s.target_inclusive is False
    assert any("EST stated" in w for w in s.warnings)


def test_by_date_without_time_is_end_of_day_utc_inclusive():
    s = q("Resolves Yes if the bill is signed by December 31, 2026.")
    assert iso(s.target_utc) == "2026-12-31T23:59:59Z"
    assert s.target_inclusive is True and s.tz_assumed is True
    assert any("read as UTC" in w for w in s.warnings)


def test_before_date_is_exclusive_start_of_day():
    s = q("Resolves Yes if the launch happens before March 1, 2027.")
    assert iso(s.target_utc) == "2027-03-01T00:00:00Z"
    assert s.target_inclusive is False


def test_end_of_day_pacific_with_inferred_year():
    s = q("Resolves Yes if announced by end of day Pacific Time on Jan 15.")
    assert iso(s.target_utc) == "2027-01-16T07:59:59Z"
    assert any("inferred 2027" in w for w in s.warnings)


def test_fixed_utc_time_iso_date():
    s = q("The value shown at 16:00 UTC on 2026-12-20 decides the question.")
    assert iso(s.target_utc) == "2026-12-20T16:00:00Z" and s.tz_assumed is False


def test_iso_datetime_with_z():
    s = q("Resolves per the reading at 2026-12-21T09:30:00Z.")
    assert iso(s.target_utc) == "2026-12-21T09:30:00Z"


def test_market_close_assumption():
    s = q("Resolves on the close of trading on Dec. 18, 2026, if the S&P 500 is over 7,000.")
    assert iso(s.target_utc) == "2026-12-18T21:00:00Z"
    assert s.primary_threshold.comparator == ">" and s.primary_threshold.number.value == 7000
    assert any("market close" in w for w in s.warnings)


def test_source_preposition_does_not_become_window_start():
    s = q("This resolves using data from FRED on December 31, 2026. https://fred.stlouisfed.org/series/DGS10")
    assert iso(s.target_utc) == "2026-12-31T23:59:59Z"
    assert s.window_start_utc is None
    assert s.series_identifier == "FRED:DGS10"


def test_between_window():
    s = q(
        "Resolves Yes if a magnitude 7.0 or greater earthquake occurs between December 12, 2026 and December 20, 2026."
    )
    assert iso(s.window_start_utc) == "2026-12-12T00:00:00Z"
    assert iso(s.target_utc) == "2026-12-20T23:59:59Z"
    assert s.primary_threshold.comparator == ">="


def test_target_after_scheduled_resolution_is_flagged():
    s = check_question(
        QuestionView(
            title="t",
            resolution_criteria="Resolves Yes if it happens by March 31, 2027.",
            open_time=OPEN,
            scheduled_resolution_time=datetime(2026, 12, 22, tzinfo=UTC),
        )
    )
    assert any("after the scheduled resolution" in w for w in s.warnings)


# --- bounds, clauses, convention, prompt block --------------------------------------------------


def test_bounds_and_out_of_range_rule_contradiction():
    s = check_question(
        QuestionView(
            title="How many?",
            resolution_criteria="If the count is greater than the upper bound, the question resolves at the upper bound.",
            question_type="numeric",
            lower_bound=0,
            upper_bound=100,
            open_lower_bound=False,
            open_upper_bound=True,
            open_time=OPEN,
        )
    )
    assert s.bound_behaviour is not None
    assert any("platform marks that bound open" in w for w in s.warnings)
    block = s.to_prompt_block()
    assert "lower 0 (closed)" in block and "upper 100 (open)" in block
    assert "has NOT resolved yet" in block


def test_rounding_and_annulment_clauses():
    s = q(
        "The figure will be rounded to one decimal place. If BLS does not publish by January 31, 2027, "
        "the question will be annulled."
    )
    assert s.rounding_rule and "rounded" in s.rounding_rule
    assert s.annulment_conditions and "annulled" in s.annulment_conditions


def test_prompt_block_states_inclusivity_in_words():
    s = q("Resolves Yes if the index closes at or above 5,000 on December 31, 2026.")
    block = s.to_prompt_block()
    assert "EXACTLY AT the threshold counts as YES" in block
    assert "2026-12-31T23:59:59Z" in block


# --- validators for M1/M2 -----------------------------------------------------------------------


def test_scale_factor_detects_millions_error():
    assert detect_scale_factor(1500, 1.0e9, 3.0e9) == 1e6
    assert detect_scale_factor(2.0e9, 1.0e9, 3.0e9) == 1.0
    assert detect_scale_factor(1500, None, 3.0e9) is None


def test_numeric_forecast_check_flags_scale_and_closed_bound():
    spec = ResolutionSpec(lower_bound=1e9, upper_bound=3e9, open_lower_bound=False, open_upper_bound=True)
    problems = check_numeric_forecast(1800, spec)
    assert any("units/scale" in p for p in problems)
    assert any("CLOSED lower bound" in p for p in problems)
    assert check_numeric_forecast(2.2e9, spec) == []


def test_threshold_probability_discrete_inclusive_vs_strict():
    # Poisson(3) counts: P(X >= 3) vs P(X > 3)
    lam = 3.0

    def cdf(x: float) -> float:
        k = math.floor(x)
        if k < 0:
            return 0.0
        return sum(math.exp(-lam) * lam**i / math.factorial(i) for i in range(k + 1))

    p_ge = threshold_probability(cdf, 3, ">=", step=1)
    p_gt = threshold_probability(cdf, 3, ">", step=1)
    p_eq = threshold_probability(cdf, 3, "==", step=1)
    assert p_ge == pytest.approx(1 - cdf(2))
    assert p_gt == pytest.approx(1 - cdf(3))
    assert p_ge - p_gt == pytest.approx(p_eq)
    assert p_eq == pytest.approx(math.exp(-lam) * lam**3 / 6)


def test_unit_scale_parsing():
    assert unit_scale("billions of USD") == 1e9
    assert unit_scale("USD (millions)") == 1e6
    assert unit_scale("thousand barrels per day") == 1e3
    assert unit_scale("%") == 1.0


# --- the LLM half -------------------------------------------------------------------------------


LLM_REPLY = {
    "target_datetime_text": "11:59 PM ET on December 31, 2026",
    "target_datetime_utc": "2027-01-01T04:59:00Z",
    "timezone_stated": "ET",
    "deadline_inclusive": True,
    "window_start_utc": None,
    "threshold_value": 4.5,
    "threshold_comparator": ">",
    "threshold_phrase": "above 4.5%",
    "threshold_unit": "%",
    "threshold_scale": 1,
    "reported_scale": None,
    "resolution_source": "BLS Employment Situation",
    "series_identifier": "LNS14000000",
    "data_vintage": "first_release",
    "rounding_rule": None,
    "annulment_conditions": None,
    "bound_behaviour": None,
    "already_happened_signal": None,
    "ambiguities": ["Unclear whether the seasonally adjusted series is meant."],
}


def test_parse_fenced_llm_reply_and_merge_records_comparator_conflict():
    text = "Here you go:\n```json\n" + json.dumps(LLM_REPLY) + "\n```"
    reply = parse_llm_reply(text)
    spec = q("Resolves Yes if the value is at or above 4.5% at 11:59 PM ET on December 31, 2026.")
    merged = merge_llm_reply(spec, reply)
    assert merged.llm_status == "ok"
    assert merged.primary_threshold.comparator == ">="  # explicit phrase read by the checker wins
    assert any("comparator" in c for c in merged.conflicts)
    assert merged.series_identifier == "LNS14000000"
    assert merged.data_vintage == "first_release"
    assert merged.ambiguities


def test_llm_fills_threshold_when_checker_finds_none():
    spec = q("Resolves Yes if the headline number beats consensus.")
    reply = dict.fromkeys(LLM_REPLY)
    reply.update(threshold_value="250", threshold_comparator=">", threshold_unit="thousand jobs", threshold_scale="1e3")
    merged = merge_llm_reply(spec, reply)
    assert merged.primary_threshold is not None
    assert merged.primary_threshold.number.value == 250_000
    assert "(LLM-read)" in merged.primary_threshold.phrase


def test_run_checker_degrades_without_llm_and_on_garbage():
    view = QuestionView(title="t", resolution_criteria="Resolves Yes if above 3% by December 31, 2026.", open_time=OPEN)

    async def garbage(system: str, user: str, max_tokens: int) -> str:
        return "I cannot comply"

    async def boom(system: str, user: str, max_tokens: int) -> str:
        raise RuntimeError("provider down")

    s1 = asyncio.run(run_checker(view, None))
    assert s1.llm_status == "skipped_budget" and s1.primary_threshold is not None
    s2 = asyncio.run(run_checker(view, garbage))
    assert s2.llm_status == "parse_error" and s2.target_utc is not None
    s3 = asyncio.run(run_checker(view, boom))
    assert s3.llm_status == "llm_error:RuntimeError"


def test_render_prompt_contains_bounds_and_criteria():
    view = QuestionView(
        title="t",
        resolution_criteria="CRIT",
        fine_print="FINE",
        question_type="numeric",
        lower_bound=0,
        upper_bound=10,
        open_lower_bound=False,
        open_upper_bound=True,
    )
    system, user = render_llm_prompt(view)
    assert "CRIT" in user and "FINE" in user and "lower=0 (closed)" in user and "upper=10 (open)" in user
    assert "Metaculus conventions" in system
