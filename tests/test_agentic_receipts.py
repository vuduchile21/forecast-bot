"""Every source a report names in its table is checked against what the run's tools returned."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date
from typing import Any

import pytest

from metaculus_bot.research.agentic import tools as agentic_tools
from metaculus_bot.research.agentic.fetch_outcomes import PlainFetchResult
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.receipts import (
    check_sources,
    date_not_seen,
    dated_ahead,
    still_claimed,
    without_receipt,
)
from metaculus_bot.research.agentic.types import LoopConfig, LoopResult, ToolOutcome
from tests.agentic_fakes import loop_config, tool_spec

_FRED = "tool: fred_series\nstatus: ok\nlinks:\n- https://fred.stlouisfed.org/series/DGS10\n\n### DGS10: 5.02"
_NEWS = "tool: search_news\nstatus: ok\nmethod: gdelt\n\n- Deadline nears (29news.com, 20261204)\n  Reuters reported a deal."


def _turn(name: str, content: str, arguments: str = "{}") -> list[dict[str, Any]]:
    call = {"id": name + content[:20], "function": {"name": name, "arguments": arguments}}
    return [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "name": name, "content": content},
    ]


def _table(*sources: str) -> str:
    rows = "\n".join(f"| {source} | 2026-12-15 | A claim. |" for source in sources)
    return f"Report.\n\n| Source | Date | What it says |\n|---|---|---|\n{rows}\n"


def _receipts(report: str, messages: list[dict[str, Any]]) -> dict[str, str]:
    return {row.name: row.receipt for row in check_sources(report, messages)}


def test_the_report_that_started_this() -> None:
    """Shutdown question, trace 413f2e96: both searches failed, then this table."""
    report = _table(
        "Congressional Budget Office (CBO) memo",
        "Reuters article",
        "White House budget team press release",
        "OPM press release (2026\u201112\u201120)",
        "No coverage of a CR expiration in early February",
    )
    failed = _turn("search_web", "tool: search_web\nstatus: error\n\nExa API key is not configured. Reuters CBO OPM")
    unbacked = without_receipt(check_sources(report, failed))
    assert unbacked == [
        "Congressional Budget Office",
        "Reuters article",
        "White House budget team press release",
        "OPM press release",
    ]


def test_a_working_lookup_does_not_vouch_for_the_others() -> None:
    """Treasury question, trace 2f3ceea9: FRED worked, so the no-evidence alarm stayed silent."""
    report = _table(
        "FRED DGS10", "Bloomberg (outlook, 2026-12-15)", "Reuters (Fed meeting)", "Market snapshot: Kalshi “10-year”"
    )
    assert _receipts(report, _turn("fred_series", _FRED)) == {
        "FRED DGS10": "opened",
        "Bloomberg": "none",
        "Reuters": "none",
        "Market snapshot: Kalshi “10-year”": "none",
    }


def test_opened_and_merely_seen_in_results_are_told_apart() -> None:
    messages = [
        *_turn("search_news", _NEWS),
        *_turn("fetch", "tool: fetch\nstatus: ok\n\ncount 5", '{"url": "https://earthquake.usgs.gov/x"}'),
    ]
    assert _receipts(_table("Reuters", "USGS catalog", "29news.com", "Axios"), messages) == {
        "Reuters": "seen",
        "USGS catalog": "opened",
        "29news.com": "seen",
        "Axios": "none",
    }


@pytest.mark.parametrize(
    "content",
    ["tool: fetch\nstatus: error\n\nHTTP 401 reuters.com", "tool: fetch\nstatus: blocked\n\nreuters.com refused"],
)
def test_a_failed_page_is_no_receipt(content: str) -> None:
    messages = _turn("fetch", content, '{"url": "https://www.reuters.com/a"}')
    assert _receipts(_table("Reuters"), messages) == {"Reuters": "none"}


def test_the_agents_own_words_are_no_receipt() -> None:
    messages = [
        {"role": "user", "content": "Resolves according to Reuters."},
        {"role": "assistant", "content": "Reuters probably covered it."},
        *_turn("run_python", "tool: run_python\nstatus: ok\n\nReuters", '{"code": "print(\'Reuters\')"}'),
    ]
    assert _receipts(_table("Reuters"), messages) == {"Reuters": "none"}


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("Own calculation", {}),
        ("Historical base rate", {}),
        ("Poisson model", {}),
        ("No market snapshot for this question", {}),
        ("-", {}),
        ("Model knowledge (from memory)", {}),
        ("Reuters (from memory)", {"Reuters": "recalled"}),
        ("St. Louis Fed", {"St. Louis Fed": "opened"}),
        ("**FRED** \u2013 `DGS10`", {"FRED": "opened"}),
    ],
)
def test_rows_that_claim_no_lookup_are_left_alone(source: str, expected: dict[str, str]) -> None:
    assert _receipts(_table(source), _turn("fred_series", _FRED)) == expected


def test_names_seen_in_real_reports() -> None:
    """From the practice runs: a type instead of a name claims nothing, and long names stay whole."""
    report = _table(
        "Official",
        "Aggregator",
        "*Associated Press* (AP) coverage",
        "Office of the Inspector General, U.S. Treasury",
        "SpaceFlightNow tracker (Dec 28, 2026)",
        "Seismological literature on rates",
    )
    assert list(_receipts(report, [])) == [
        "Associated Press",
        "Office of the Inspector General, U.S. Treasury",
        "SpaceFlightNow tracker",
        "Seismological literature on rates",
    ]


def test_a_row_reporting_a_failed_lookup_claims_nothing() -> None:
    report = "| Source | Date | Note |\n|---|---|---|\n| USGS | n/a | Could not be retrieved |\n"
    assert not check_sources(report, [])


def test_other_tables_are_ignored() -> None:
    report = "| Event | Date | Source tier |\n|---|---|---|\n| Reuters strike | 2023 | A |\n"
    assert not check_sources(report, [])


def _reply(content: str | None, call: str | None = None) -> dict[str, Any]:
    calls = [{"id": "1", "function": {"name": call, "arguments": "{}"}}] if call else []
    return {"choices": [{"message": {"content": content, "tool_calls": calls}, "finish_reason": "stop"}]}


async def _session(replies: list[dict[str, Any]], *, config: LoopConfig | None = None) -> tuple[LoopResult, list[str]]:
    asked: list[str] = []

    async def fred(**_: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="DGS10 2026-12-15 5.02", links=["https://fred.stlouisfed.org/series/DGS10"])

    async def llm(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        asked.append(str(messages[-1]["content"]))
        return replies[len(asked) - 1]

    tools = [tool_spec("fred_series", fred)]
    result = await run_agentic_loop("s", "u", tools, config or loop_config(), llm_call=llm)
    return result, asked


@pytest.mark.asyncio
async def test_the_agent_is_asked_once_and_a_clean_second_report_raises_no_alarm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    replies = [_reply(None, "fred_series"), _reply(_table("FRED", "Reuters")), _reply(_table("FRED"))]
    with caplog.at_level(logging.WARNING):
        result, asked = await _session(replies)
    assert "Reuters" in asked[2]
    assert "FRED" not in asked[2]
    assert result.telemetry.draft_sources == {"FRED": "opened", "Reuters": "none"}
    assert result.telemetry.final_sources == {"FRED": "opened"}
    assert "Unverified" not in result.findings_markdown
    assert "RESEARCH_UNBACKED_SOURCES" not in caplog.text


@pytest.mark.asyncio
async def test_a_source_that_stays_unbacked_is_flagged_to_every_reader(caplog: pytest.LogCaptureFixture) -> None:
    replies = [_reply(None, "fred_series"), *[_reply(_table("FRED", "Reuters"))] * 2]
    with caplog.at_level(logging.WARNING):
        result, asked = await _session(replies)
    note = "Unverified. No tool in this investigation returned these sources, so give them no weight: Reuters."
    assert len(asked) == 3
    assert note in result.findings_markdown
    assert result.continuation_context is not None
    assert note in result.continuation_context.messages[-1]["content"]
    assert sum("RESEARCH_UNBACKED_SOURCES: count=1" in record.message for record in caplog.records) == 1


@pytest.mark.asyncio
async def test_observing_counts_and_alarms_but_changes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    replies = [_reply(None, "fred_series"), _reply(_table("Reuters"))]
    with caplog.at_level(logging.WARNING):
        result, asked = await _session(replies, config=replace(loop_config(), enforce_receipts=False))
    assert len(asked) == 2
    assert result.telemetry.final_sources == {"Reuters": "none"}
    assert "Unverified" not in result.findings_markdown
    assert "RESEARCH_UNBACKED_SOURCES" in caplog.text


@pytest.mark.asyncio
async def test_an_empty_second_answer_keeps_the_flagged_first_report() -> None:
    replies = [_reply(None, "fred_series"), _reply(_table("Reuters")), _reply("")]
    result, _ = await _session(replies)
    assert "| Reuters |" in result.findings_markdown
    assert "Unverified" in result.findings_markdown


@pytest.mark.asyncio
async def test_a_blind_report_is_sent_back_for_evidence_first_then_for_its_sources() -> None:
    replies = [_reply(_table("Reuters"))] * 3
    config = replace(loop_config(), has_briefing=False)
    asked: list[str] = []

    async def llm(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        asked.append(str(messages[-1]["content"]))
        return replies[len(asked) - 1]

    await run_agentic_loop("s", "u", [], config, llm_call=llm)
    assert "without having read a single source" in asked[1]
    assert "Reuters" in asked[2]
    assert len(asked) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [True, False])
async def test_a_bare_forecast_is_asked_once_for_a_written_report(enforce: bool) -> None:
    """At low effort the model often ends with only its odds, which are private, so colleagues would read nothing."""
    replies = [_reply(None, "fred_series"), _reply('{"question_type": "binary", "posterior_prob": 0.28}')]
    config = replace(loop_config(), enforce_receipts=enforce)
    for last in (_table("FRED"), "Prose without a table."):
        result, asked = await _session([*replies, _reply(last)], config=config)
        assert "was your private forecast" in asked[2]
        assert len(asked) == 3
        assert last.strip() in result.findings_markdown


def test_a_source_moved_from_the_table_into_the_text_is_still_found() -> None:
    """Starship question, trace 89ef3793's rerun: the agent dropped its table and kept the claims."""
    draft = check_sources(_table("Reuters (space coverage)", "SpaceNews", "SpaceX website", "Politico"), [])
    report = (
        "SpaceX lists the next flight for February.\n"
        "* Reputable outlets (Reuters, SpaceNews) have reported on the cadence.\n"
        "No Politico article could be found, and Politico was unavailable."
    )
    assert [row.key for row in still_claimed(draft, report, "Will SpaceX launch?")] == ["Reuters", "SpaceNews"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second", [_table("Reuters (memory)"), "Reuters reported a deal."], ids=["relabelled as memory", "moved to text"]
)
async def test_the_two_ways_the_agent_kept_its_sources_are_both_flagged(
    second: str, caplog: pytest.LogCaptureFixture
) -> None:
    result, _ = await _session([_reply(None, "fred_series"), _reply(_table("Reuters")), _reply(second)])
    assert result.findings_markdown.count("give them no weight: Reuters") == 1
    assert "RESEARCH_UNBACKED_SOURCES: count=1" in caplog.text


@pytest.mark.asyncio
async def test_a_blind_report_says_so_at_the_top_even_when_it_names_no_source() -> None:
    async def llm(_messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        return _reply("The bill is expected to pass by January 15.")

    config = replace(loop_config(), has_briefing=False)
    result = await run_agentic_loop("s", "u", [], config, llm_call=llm)
    body = result.findings_markdown.split("\n\n", 1)[1]
    assert body.startswith("**Unverified. No lookup in this investigation returned anything")


def test_a_missing_page_is_no_receipt() -> None:
    """New Glenn question, trace of seed 11: the agent guessed an address and got the site's own "not found" page."""
    page = "tool: fetch\nstatus: ok\n\nTitle: Page not found - SpaceNews\nWarning: Target URL returned error 404: Not Found"
    messages = _turn("fetch", page, '{"url": "https://spacenews.com/blue-origin-new-glenn-launch-window-2027"}')
    assert _receipts(_table("SpaceNews article"), messages) == {"SpaceNews article": "none"}


@pytest.mark.parametrize(
    ("dated", "ahead"),
    [
        ("2027-01-25", True),
        ("2026\u201112\u201130", True),
        ("15\u202fJanuary\u202f2027", True),
        ("January 5, 2027", True),
        ("January 2027", True),
        ("2026-12-26 to 2027-01-24", True),
        ("2026-12-27", False),  # already tomorrow somewhere
        ("2026-12-26", False),
        ("2024-2027", False),
        ("2027-13-45", False),
        ("n/a", False),
    ],
)
def test_a_source_dated_after_today_cannot_exist(dated: str, ahead: bool) -> None:
    report = f"| Source | Date | What it says |\n|---|---|---|\n| USGS Earthquake Catalog | {dated} | 17 events. |\n"
    assert dated_ahead(report, date(2026, 12, 26)) == (["USGS Earthquake Catalog"] if ahead else [])


def test_a_timetable_may_look_ahead() -> None:
    report = "| Source | Date | Note |\n|---|---|---|\n| BLS release schedule | 2027-01-08 | Next report. |\n"
    assert not dated_ahead(report, date(2026, 12, 26))


@pytest.mark.asyncio
async def test_a_future_dated_source_is_flagged_even_when_the_site_was_read(caplog: pytest.LogCaptureFixture) -> None:
    report = "| Source | Date | Note |\n|---|---|---|\n| FRED | 2999-01-01 | 5.02 |\n"
    result, _ = await _session([_reply(None, "fred_series"), _reply(report)])
    assert "dated after today, so they cannot exist yet: FRED." in result.findings_markdown
    assert "RESEARCH_FUTURE_DATED_SOURCES: count=1" in caplog.text


@pytest.mark.asyncio
async def test_fetch_reports_a_sites_own_error_page_as_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://spacenews.com/guessed-address"
    text = "Title: Page not found - SpaceNews\n\nWarning: Target URL returned error 404: Not Found\n\nMenu"

    async def ladder(*_: Any, **__: Any) -> PlainFetchResult:
        return PlainFetchResult(url=url, status="ok", method="plain", text=text, links=[])

    monkeypatch.setattr(agentic_tools, "_fetch_via_ladder", ladder)
    outcome = await agentic_tools.fetch(url)
    assert outcome.status == "error"
    assert "Page not found" in outcome.content_markdown


_CDC = "tool: fetch\nstatus: ok\nlinks:\n- https://www.cdc.gov/x\n\nUpdated on December 18, 2026. As of December 17, 2026, 9,210 cases."


@pytest.mark.parametrize(
    ("source", "dated", "expected"),
    [
        ("CDC page", "2026-12-17", []),
        ("CDC page", "18 December 2026", []),
        ("CDC page", "2026-12-01", []),  # "December 2026" is on the page as a month: the lenient side
        ("CDC page", "2026-11-24", ["CDC page (2026-11-24)"]),
        ("CDC page", "2026-12-26", []),  # the day it looked
        ("CDC page", "2027-01-15", []),  # dated_ahead reports it
        ("Reuters", "2026-11-24", []),  # no receipt at all, already reported by name
        ("CDC page", "n/a", []),
    ],
)
def test_a_date_that_never_came_back_is_reported(source: str, dated: str, expected: list[str]) -> None:
    """Measles question, seed 11: one CDC page came back and the report cited it on four other dates."""
    page = _CDC + (" December 2026" if dated == "2026-12-01" else "")
    report = f"| Source | Date | Note |\n|---|---|---|\n| {source} | {dated} | A claim. |\n"
    assert date_not_seen(report, _turn("fetch", page), date(2026, 12, 26)) == expected


def test_a_date_printed_by_python_was_seen() -> None:
    messages = [*_turn("fred_series", _FRED), *_turn("run_python", "tool: run_python\nstatus: ok\n\n2023-12-01 3.8")]
    report = "| Source | Date | Note |\n|---|---|---|\n| FRED | 2023-12-01 | 3.8 |\n"
    assert not date_not_seen(report, messages, date(2026, 12, 26))


@pytest.mark.asyncio
async def test_a_date_that_never_came_back_warns_the_reader(caplog: pytest.LogCaptureFixture) -> None:
    report = "| Source | Date | Note |\n|---|---|---|\n| FRED | 2001-05-05 | 5.02 |\n"
    result, _ = await _session([_reply(None, "fred_series"), _reply(report)])
    assert "carries these dates: FRED (2001-05-05)." in result.findings_markdown
    assert "RESEARCH_DATES_NOT_SEEN: count=1" in caplog.text
    assert result.telemetry.sources_date_not_seen == ["FRED (2001-05-05)"]
