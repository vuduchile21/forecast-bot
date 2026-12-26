"""A database asked about days that have not happened answers 0, and the agent took that for the forecast."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.tools import flag_unreached_period
from metaculus_bot.research.agentic.types import ToolOutcome

TODAY = date(2026, 12, 26)
COUNT = "https://earthquake.usgs.gov/fdsnws/event/1/count?minmagnitude=6"


def _ask(query: str, body: str = "0", status: str = "ok") -> ToolOutcome:
    return flag_unreached_period(f"{COUNT}{query}", ToolOutcome(content_markdown=body, status=status), TODAY)


@pytest.mark.parametrize(
    "query",
    [
        "&starttime=2027-01-01&endtime=2027-01-14",
        "&starttime=2027-01-01T00:00:00Z&endtime=2027-01-14T23:59:59Z",
        "&starttime=2027-01-01",
    ],
)
def test_a_bare_answer_about_a_future_period_counts_as_nothing_read(query: str) -> None:
    outcome = _ask(query)
    assert outcome.status == "empty"
    assert "Today is 2026-12-26" in outcome.content_markdown
    assert outcome.content_markdown.endswith("\n\n0")


def test_a_period_that_runs_past_today_keeps_its_answer_with_a_note() -> None:
    outcome = _ask("&starttime=2026-01-01&endtime=2026-12-31", "137")
    assert outcome.status == "ok"
    assert "has not happened yet" in outcome.content_markdown
    assert outcome.content_markdown.endswith("137")


def test_a_page_about_future_dates_can_still_be_read() -> None:
    assert _ask("&from=2027-01-01", "Release calendar. " * 40).status == "ok"


@pytest.mark.parametrize(
    "query",
    ["&starttime=2025-01-01&endtime=2025-12-31", "&endtime=2026-12-27", "", "&id=2027-13-45", "&id=92027-01-011"],
)
def test_past_periods_and_other_numbers_are_left_alone(query: str) -> None:
    outcome = _ask(query, "145")
    assert (outcome.status, outcome.content_markdown) == ("ok", "145")


def test_a_failed_fetch_keeps_its_own_message() -> None:
    assert _ask("&starttime=2027-01-01", "HTTP 503", "error").content_markdown == "HTTP 503"


@pytest.mark.asyncio
async def test_the_agents_fetch_tool_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_fetch(*_: Any, **__: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="0")

    monkeypatch.setattr(agentic_tools, "fetch", fake_fetch)
    tool = next(t for t in agentic_tools.build_gap_fill_tools("") if t.name == "fetch")
    outcome = await tool.handler(url=f"{COUNT}&starttime=2099-01-01&endtime=2099-01-14")
    assert outcome.status == "empty"


def test_a_real_zero_for_a_past_period_is_kept() -> None:
    outcome = _ask("&starttime=2026-12-20&endtime=2026-12-21", "0")
    assert (outcome.status, outcome.content_markdown) == ("ok", "0")


def test_a_long_answer_about_a_future_period_gets_the_note_but_is_not_called_empty() -> None:
    outcome = _ask("&starttime=2027-01-01&endtime=2027-01-14", "x" * 200)
    assert outcome.status == "ok"
    assert "has not happened yet" in outcome.content_markdown


@pytest.mark.parametrize("query", ["&d=2027/01/01", "&d=01-14-2027", "&d=20270101", "&q=since%202027-01-01"])
def test_known_gap_dates_written_another_way_are_not_seen(query: str) -> None:
    assert _ask(query).status == "ok"


@pytest.mark.parametrize(
    "url",
    [
        "https://clinicaltrials.gov/api/v2/studies?filter.advanced=AREA[StudyFirstPostDate]RANGE[2027-01-01,2027-01-14]",
        "https://api.crossref.org/works?rows=0&filter=from-created-date:2027-01-01,until-created-date:2027-01-14",
    ],
)
def test_other_databases_are_covered(url: str) -> None:
    assert flag_unreached_period(url, ToolOutcome(content_markdown='{"total":0}'), TODAY).status == "empty"
