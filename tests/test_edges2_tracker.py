"""edges-2 item 1: the tracker-threshold rule (research block + binary prompt rule), offline.

The nb35291 losses (-197 to -110 h2h) were tracker questions forecast from stale or missing latest
values, with "No" read as the status quo. These tests pin that the classifier fires on that family and
refuses look-alikes, that the block carries the computed deadline arithmetic and the persistence status
quo, that the provider is wired behind its flag and the tier plan, and that only the binary prompt
carries the rule.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any, cast

import pytest

from metaculus_bot import prompts
from metaculus_bot.research import tracker_threshold
from metaculus_bot.research.orchestrator import ResearchOrchestrator
from metaculus_bot.research.section_format import PROVIDER_SECTION_HEADERS
from metaculus_bot.research.tier_plan import PROVIDER_TRACKER, research_plan_scope
from metaculus_bot.research.tracker_threshold import (
    TRACKER_ENABLED_ENV,
    classify_tracker_question,
    render_tracker_block,
    tracker_threshold_provider,
)
from metaculus_bot.tier_profiles import TIER_PROFILES, Tier
from tests.conftest import make_mock_binary_question, make_mock_mc_question, make_mock_numeric_question

NOW = datetime(2026, 12, 1, 12, tzinfo=UTC)

# The five nb35291 shapes (paraphrased titles) plus two other tracker phrasings.
TRACKERS = [
    ("Will Miami's daily high temperature exceed 85 on December 20, 2026?", 85.0, "up", date(2026, 12, 20)),
    ("Will the Anchorage temperature fall below -20 before December 15, 2026?", -20.0, "down", date(2026, 12, 15)),
    ("Will the Virginia Beach median home price be $400,000 or more on December 31, 2026?", 400_000.0, "up", None),
    ("Will Trump's net favorability rating be above -10 on December 20, 2026?", -10.0, "up", date(2026, 12, 20)),
    ("Will New Zealand's cumulative pertussis cases reach 1,000 by December 31, 2026?", 1000.0, "up", None),
    ("Will Delhi's AQI drop below 200 by 2026-12-10?", 200.0, "down", date(2026, 12, 10)),
    ("Will US crude inventories top 450 million barrels by December 24, 2026?", 450e6, "up", date(2026, 12, 24)),
]


class TestClassifier:
    @pytest.mark.parametrize(("title", "threshold", "direction", "deadline"), TRACKERS)
    def test_fires_on_the_tracker_family(
        self, title: str, threshold: float, direction: str, deadline: date | None
    ) -> None:
        q = classify_tracker_question(title, now=NOW, resolve_date=date(2026, 12, 31))
        assert q is not None
        assert q.threshold == pytest.approx(threshold)
        assert q.direction == direction
        assert q.deadline == (deadline or date(2026, 12, 31))
        assert q.days_left == (q.deadline - NOW.date()).days

    @pytest.mark.parametrize(
        "title",
        [
            "Will Smith win the Senate election by November 3, 2026?",  # an act, not a series
            "Will SpaceX launch Starship before December 31, 2026?",  # no comparator and number
            "Which party will control the House after 2026?",
            "How many measles cases will the CDC report in 2026?",  # numeric, not a threshold
        ],
    )
    def test_refuses_look_alikes(self, title: str) -> None:
        assert classify_tracker_question(title, now=NOW, resolve_date=date(2026, 12, 31)) is None

    def test_exclusion_guard_alone_refuses(self) -> None:
        """Test of the test: the same title passes once the act word is gone, so only the guard refuses it."""
        refused = "Will the bill's vote count exceed 60 by December 31, 2026?"
        accepted = refused.replace("vote count", "cosponsor count")
        assert classify_tracker_question(refused, now=NOW) is None
        assert classify_tracker_question(accepted, now=NOW) is not None

    def test_needs_a_deadline(self) -> None:
        assert classify_tracker_question("Will the Delhi AQI fall below 200?", now=NOW) is None
        assert classify_tracker_question("Will the Delhi AQI fall below 200?", now=NOW, resolve_date=date(2027, 1, 1))

    def test_deadline_in_the_past_is_not_this_question(self) -> None:
        assert classify_tracker_question("Will X exceed 5 by November 1, 2026?", now=NOW) is None

    def test_title_date_beats_criteria_and_resolve_date(self) -> None:
        q = classify_tracker_question(
            "Will gold close above $3,000 on December 12, 2026?",
            "Resolves by January 5, 2027 per LBMA.",
            now=NOW,
            resolve_date=date(2027, 1, 9),
        )
        assert q is not None
        assert q.deadline == date(2026, 12, 12)

    def test_scale_suffixes(self) -> None:
        q = classify_tracker_question("Will Bitcoin close above $120k on December 30, 2026?", now=NOW)
        assert q is not None
        assert q.threshold == pytest.approx(120_000.0)
        q = classify_tracker_question("Will ETF inflows exceed 2.5 billion by December 30, 2026?", now=NOW)
        assert q is not None
        assert q.threshold == pytest.approx(2.5e9)


class TestBlock:
    def test_block_states_the_arithmetic_and_persistence_status_quo(self) -> None:
        q = classify_tracker_question(TRACKERS[4][0], now=NOW)
        assert q is not None
        block = render_tracker_block(q, NOW)
        assert "2026-12-31" in block
        assert f"{q.days_left} days" in block
        assert "LATEST published value" in block
        assert "CURRENT VALUE PERSISTS" in block
        assert ">= 1,000" in block

    def test_down_direction_renders_down(self) -> None:
        q = classify_tracker_question(TRACKERS[5][0], now=NOW)
        assert q is not None
        block = render_tracker_block(q, NOW)
        assert "<= 200" in block
        assert "fall to or below" in block

    async def test_provider_renders_only_for_binary_trackers(self) -> None:
        q = make_mock_binary_question()
        q.question_text = f"Will Delhi's AQI drop below 200 by {(datetime.now(UTC) + timedelta(days=9)).date()}?"
        q.resolution_criteria = ""
        out = await tracker_threshold_provider()(q)
        assert "CURRENT VALUE PERSISTS" in out

        q.question_text = "Will it rain?"
        assert await tracker_threshold_provider()(q) == ""
        num = make_mock_numeric_question(question_text="Will Delhi's AQI drop below 200 by 2099-01-01?")
        assert await tracker_threshold_provider()(num) == ""

    def test_section_header_is_registered(self) -> None:
        assert PROVIDER_SECTION_HEADERS["tracker_threshold"] == tracker_threshold.TRACKER_SECTION_HEADER


class TestWiring:
    def test_orchestrator_runs_it_only_when_enabled_and_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        orch = ResearchOrchestrator(default_llm=cast(Any, None), summarizer_llm=cast(Any, None))
        monkeypatch.delenv(TRACKER_ENABLED_ENV, raising=False)
        assert "tracker_threshold" not in [n for _, n in orch._select_research_providers()]
        monkeypatch.setenv(TRACKER_ENABLED_ENV, "true")
        assert "tracker_threshold" in [n for _, n in orch._select_research_providers()]
        for tier in (Tier.FULL, Tier.LEAN, Tier.MINIMAL):
            with research_plan_scope(TIER_PROFILES[tier].research):
                assert "tracker_threshold" in [n for _, n in orch._select_research_providers()]
        with research_plan_scope(TIER_PROFILES[Tier.FLOOR].research):
            assert "tracker_threshold" not in [n for _, n in orch._select_research_providers()]

    def test_every_tier_above_floor_allows_it(self) -> None:
        for tier in (Tier.FULL, Tier.LEAN, Tier.MINIMAL):
            assert PROVIDER_TRACKER in TIER_PROFILES[tier].research.providers


def _collapse(text: str) -> str:
    """The prompts are dedented after interpolation, so compare whitespace-collapsed text."""
    return " ".join(text.split())


class TestPromptRule:
    def test_binary_prompt_carries_the_rule(self) -> None:
        q = make_mock_binary_question()
        rendered = _collapse(prompts.binary_prompt(q, research="r"))
        assert _collapse(prompts._TRACKER_THRESHOLD_RULE) in rendered
        assert _collapse(prompts._ANCHOR_DATE_RULE) in rendered

    def test_mc_prompt_does_not(self) -> None:
        rendered = _collapse(prompts.multiple_choice_prompt(make_mock_mc_question(), research="r"))
        assert _collapse(prompts._TRACKER_THRESHOLD_RULE) not in rendered
