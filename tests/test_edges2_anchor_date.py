"""edges-2 item 6: anchor-date discipline (backlog task-21), offline.

Pins: which questions it applies to, the cadence allowance, the newest-anchor scan (only lines that state a
latest / as-of value count; future dates never do), the fresh / stale / missing verdict against the open date,
the re-fetch (called only when stale or missing, appended under its header, failures keep the bundle), the
value-free marker, the orchestrator gates (benchmarking, fast path, loop-less tier, thin budget, flag) and
the prompt rule.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

from metaculus_bot import prompts
from metaculus_bot.research import orchestrator as orchestrator_module
from metaculus_bot.research.anchor_date import (
    ANCHOR_DATE_CHECK_ENABLED_ENV,
    ANCHOR_REFRESH_HEADER,
    STATUS_FRESH,
    STATUS_MISSING,
    STATUS_NOT_APPLICABLE,
    STATUS_STALE,
    anchor_applies,
    assess_anchor,
    check_and_refresh_anchor,
    format_anchor_marker,
    newest_anchor_date,
    stale_days_for,
)
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.tier_plan import research_plan_scope
from metaculus_bot.tier_profiles import TIER_PROFILES, Tier
from tests.conftest import make_mock_binary_question, make_mock_mc_question, make_mock_numeric_question

NOW = datetime(2026, 12, 17, 12, tzinfo=UTC)
OPEN = datetime(2026, 12, 15, tzinfo=UTC)


def numeric_q(text: str = "What will the US unemployment rate be for December 2026?"):
    q = make_mock_numeric_question(question_text=text)
    q.open_time = OPEN
    q.scheduled_resolution_time = OPEN + timedelta(days=40)
    return q


class Recorder:
    def __init__(self, answer: str | Exception = "Value 4.4% as of 2026-12-05 (BLS).") -> None:
        self.answer = answer
        self.calls: list[tuple[str, str]] = []

    async def __call__(self, crux: str, question_text: str) -> str:
        self.calls.append((crux, question_text))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class TestScan:
    def test_only_anchor_lines_count(self) -> None:
        bundle = (
            "News from 2026-12-16: markets rallied.\n"  # not an anchor line
            "- UNRATE latest: 4.2 (as of 2026-10-01; series frequency: monthly)\n"
            "- EURUSD=X: 1.08, last_obs_ts 2026-11-20T15:02Z, age 2 min\n"
        )
        assert newest_anchor_date(bundle, NOW.date()) == date(2026, 11, 20)

    def test_long_and_month_year_forms(self) -> None:
        assert newest_anchor_date("The latest reading, as of December 3, 2026, was 41.", NOW.date()) == date(
            2026, 12, 3
        )
        assert newest_anchor_date("Most recent print: November 2026 CPI", NOW.date()) == date(2026, 11, 1)

    def test_future_dates_are_not_anchors(self) -> None:
        assert newest_anchor_date("Latest schedule: next release 2027-01-10", NOW.date()) is None

    def test_no_anchor(self) -> None:
        assert newest_anchor_date("Nothing dated here.", NOW.date()) is None


class TestVerdict:
    def test_applies_to_numeric_and_tracker_binaries_only(self) -> None:
        assert anchor_applies(numeric_q(), NOW)
        tracker = make_mock_binary_question()
        tracker.question_text = "Will Delhi's AQI fall below 200 by December 31, 2026?"
        tracker.resolution_criteria = ""
        assert anchor_applies(tracker, NOW)
        plain = make_mock_binary_question()
        plain.question_text = "Will the summit happen?"
        assert not anchor_applies(plain, NOW)
        assert not anchor_applies(make_mock_mc_question(), NOW)

    @pytest.mark.parametrize(
        ("text", "days"),
        [
            ("What will Bitcoin's daily close be?", 7),
            ("Weekly jobless claims for the week of Jan 4?", 14),
            ("What will the CPI be for December?", 45),
            ("What will Q4 GDP growth be?", 120),
            ("What will annual emissions be?", 400),
            ("How many measles cases?", 30),
        ],
    )
    def test_cadence(self, text: str, days: int) -> None:
        assert stale_days_for(text) == days

    def test_fresh_stale_missing(self) -> None:
        q = numeric_q()  # monthly: 45 days before the Dec 15 open -> Oct 31
        assert assess_anchor(q, "latest value as of 2026-11-01", NOW).status == STATUS_FRESH
        verdict = assess_anchor(q, "latest value as of 2026-10-30", NOW)
        assert verdict.status == STATUS_STALE
        assert verdict.cutoff == date(2026, 10, 31)
        assert assess_anchor(q, "no dates", NOW).status == STATUS_MISSING
        assert assess_anchor(make_mock_mc_question(), "", NOW).status == STATUS_NOT_APPLICABLE

    def test_boundary_is_inclusive(self) -> None:
        """Test of the test: the cutoff day itself is fresh, the day before is stale."""
        q = numeric_q()
        assert assess_anchor(q, "as of 2026-10-31", NOW).status == STATUS_FRESH
        assert assess_anchor(q, "as of 2026-10-30", NOW).status == STATUS_STALE


class TestRefresh:
    async def test_fresh_does_not_search(self) -> None:
        search = Recorder()
        bundle = "latest value as of 2026-12-01"
        assert await check_and_refresh_anchor(numeric_q(), bundle, search, now=NOW) == bundle
        assert search.calls == []

    async def test_stale_searches_and_appends(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.INFO, logger="metaculus_bot")
        search = Recorder()
        out = await check_and_refresh_anchor(numeric_q(), "latest value as of 2026-09-01", search, now=NOW)
        assert len(search.calls) == 1
        assert "2026-09-01" in search.calls[0][0]
        assert ANCHOR_REFRESH_HEADER in out
        assert "4.4% as of 2026-12-05" in out
        markers = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ANCHOR_CHECK:")]
        assert markers == ["ANCHOR_CHECK: question=42 status=stale", "ANCHOR_CHECK: question=42 status=refetched"]

    async def test_missing_searches(self) -> None:
        search = Recorder()
        out = await check_and_refresh_anchor(numeric_q(), "nothing dated", search, now=NOW)
        assert len(search.calls) == 1
        assert ANCHOR_REFRESH_HEADER in out

    @pytest.mark.parametrize("answer", [RuntimeError("boom"), "", "   "])
    async def test_failed_or_empty_refetch_keeps_the_bundle(self, answer: str | Exception) -> None:
        out = await check_and_refresh_anchor(numeric_q(), "nothing dated", Recorder(answer), now=NOW)
        assert out == "nothing dated"

    def test_marker_is_value_free(self) -> None:
        assert format_anchor_marker(5, "stale") == "ANCHOR_CHECK: question=5 status=stale"


class TestOrchestratorGates:
    def _orch(self, *, benchmarking: bool = False) -> ResearchOrchestrator:
        return ResearchOrchestrator(
            default_llm=cast(Any, None), summarizer_llm=cast(Any, None), is_benchmarking=benchmarking
        )

    @pytest.fixture
    def search(self, monkeypatch: pytest.MonkeyPatch) -> Recorder:
        rec = Recorder()

        async def fake(crux: str, question_text: str, **_: Any) -> str:
            return await rec(crux, question_text)

        monkeypatch.setattr(orchestrator_module, "run_targeted_search", fake)
        monkeypatch.setenv(ANCHOR_DATE_CHECK_ENABLED_ENV, "true")
        return rec

    async def test_runs_when_enabled(self, search: Recorder) -> None:
        out = await self._orch()._anchor_check(numeric_q(), "nothing dated", None, fast_path=False)
        assert ANCHOR_REFRESH_HEADER in out
        assert len(search.calls) == 1

    async def test_gates(self, search: Recorder, monkeypatch: pytest.MonkeyPatch) -> None:
        q = numeric_q()
        assert await self._orch(benchmarking=True)._anchor_check(q, "x", None, fast_path=False) == "x"
        assert await self._orch()._anchor_check(q, "x", None, fast_path=True) == "x"
        thin = cast(Any, SimpleNamespace(remaining_s=lambda: 60.0))
        assert await self._orch()._anchor_check(q, "x", thin, fast_path=False) == "x"
        with research_plan_scope(TIER_PROFILES[Tier.FLOOR].research):
            assert await self._orch()._anchor_check(q, "x", None, fast_path=False) == "x"
        monkeypatch.setenv(ANCHOR_DATE_CHECK_ENABLED_ENV, "false")
        assert await self._orch()._anchor_check(q, "x", None, fast_path=False) == "x"
        assert search.calls == []
        monkeypatch.setenv(ANCHOR_DATE_CHECK_ENABLED_ENV, "true")
        with research_plan_scope(TIER_PROFILES[Tier.MINIMAL].research):
            roomy = cast(Any, SimpleNamespace(remaining_s=lambda: 900.0))
            assert ANCHOR_REFRESH_HEADER in await self._orch()._anchor_check(q, "x", roomy, fast_path=False)


class TestPrompt:
    def test_numeric_prompt_carries_the_anchor_rule(self) -> None:
        def collapse(t: str) -> str:
            return " ".join(t.split())

        q = make_mock_numeric_question(with_open_resolve_times=True)
        assert collapse(prompts._ANCHOR_DATE_RULE) in collapse(prompts.numeric_prompt(q, "r", "lo", "hi"))
