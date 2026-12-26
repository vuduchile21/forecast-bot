"""The loop is offered only search tools that can work, and an evidence-free session is an error."""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import logging
import time
from typing import Any

import pytest

from metaculus_bot.cli import PAID_FALLBACK_KEY_ENVS
from metaculus_bot.research.agentic import open_search, tools
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.tools import _asknews_disabled_outcome, _with_working_search, build_gap_fill_tools
from metaculus_bot.research.agentic.types import LoopResult, ToolOutcome
from metaculus_bot.research.agentic_gap_fill import _fallback_reason
from tests.agentic_fakes import loop_config, tool_spec


def test_no_search_tool_needs_a_key_the_bot_refuses_to_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    """The production key set: every paid key absent, because the CLI will not start with one."""
    for name in (*PAID_FALLBACK_KEY_ENVS, "ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET"):
        monkeypatch.delenv(name, raising=False)
    searches = {tool.name: tool.handler for tool in build_gap_fill_tools("topic") if tool.name.startswith("search_")}
    assert searches == {
        "search_news": open_search.search_news_open,
        "search_wikipedia": open_search.search_wikipedia,
    }


@pytest.mark.parametrize(
    ("query", "terms"),
    [
        ("latest news about the government shutdown January 2027", "government shutdown"),
        ("US shutdown odds", '"united states" shutdown odds'),
        ("U.S. shutdown", '"united states" shutdown'),
        ("EU tariffs", '"european union" tariffs'),
        ("G7 summit", '"G7 summit"'),
        ("H5N1 cases", "H5N1 cases"),
        ("budget 2027", "budget 2027"),
        ("how many strong earthquakes will hit Japan", "Japan many strong"),
        ("the latest news", ""),
        ("M7.0 earthquake", '"M7.0" earthquake'),
        ("S&P 500", '"S&P" 500'),
        ("São Paulo mayor", "São Paulo mayor"),
        ("korea missile OR nuclear", "korea missile nuclear"),
        ("In 2027", "2027"),
        ("AI", ""),
    ],
)
def test_gdelt_terms_keep_what_carries_the_question(query: str, terms: str) -> None:
    assert open_search.gdelt_terms(query) == terms


_ARTICLE = {"title": "Senate &amp; House", "url": "https://e.org/a", "domain": "e.org", "seendate": "20261224T1"}
_PORTAL_DAY = {"title": "Portal:Current events/2026 December 20", "snippet": "Senate <b>votes</b> &quot;no&quot;"}


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Scripted answers per host; an exception is raised, and a host out of answers fails the test."""
    script: dict[str, list[Any]] = {"gdelt": [], "wikipedia": []}

    async def get_json(url: str, _params: dict[str, str]) -> Any:
        answer = script["gdelt" if url == open_search.GDELT_URL else "wikipedia"].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(open_search, "_GDELT_SPACING_S", 0.0)
    monkeypatch.setattr(open_search, "_gdelt", open_search._Turnstile())
    monkeypatch.setattr(open_search, "_get_json", get_json)
    return script


@pytest.mark.asyncio
async def test_news_survives_one_refusal_and_malformed_rows(answers: dict[str, list[Any]]) -> None:
    answers["gdelt"] = [
        open_search.OpenSearchError("Please limit"),
        {"articles": [None, "x", {"title": "?"}, _ARTICLE]},
    ]
    outcome = await open_search.search_news_open("Senate appropriations")
    assert outcome.status == "ok"
    assert "Senate & House (e.org, 20261224)\n  https://e.org/a" in outcome.content_markdown
    assert outcome.content_markdown.count("\n- ") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("gdelt", [[{}], [{"articles": "none"}], [open_search.OpenSearchError("HTTP 429")] * 2])
async def test_news_falls_back_to_current_events(answers: dict[str, list[Any]], gdelt: list[Any]) -> None:
    answers["gdelt"], answers["wikipedia"] = list(gdelt), [{"query": {"search": [_PORTAL_DAY]}}]
    outcome = await open_search.search_news_open("Senate appropriations")
    assert (outcome.status, outcome.method) == ("ok", "current_events")
    assert "https://en.wikipedia.org/wiki/Portal:Current_events/2026_December_20" in outcome.content_markdown
    assert 'Senate votes "no"' in outcome.content_markdown


@pytest.mark.asyncio
async def test_the_fallback_widens_to_the_leading_name(monkeypatch: pytest.MonkeyPatch) -> None:
    searched: list[str] = []

    async def get_json(url: str, params: dict[str, str]) -> Any:
        if url == open_search.GDELT_URL:
            return {}
        searched.append(params["srsearch"])
        return {"query": {"search": [_PORTAL_DAY] if len(searched) == 2 else []}}

    monkeypatch.setattr(open_search, "_gdelt", open_search._Turnstile())
    monkeypatch.setattr(open_search, "_get_json", get_json)
    assert (await open_search.search_news_open("Kilauea lava fountaining January 2027")).status == "ok"
    assert searched == ['intitle:"Current events" Kilauea lava fountaining', 'intitle:"Current events" Kilauea']


@pytest.mark.asyncio
@pytest.mark.parametrize(("gdelt", "status"), [([{}], "empty"), ([TimeoutError(), TimeoutError()], "error")])
async def test_when_both_give_nothing_the_first_answer_stands(
    answers: dict[str, list[Any]], gdelt: list[Any], status: str
) -> None:
    answers["gdelt"], answers["wikipedia"] = list(gdelt), [{"query": {"search": []}}] * 2
    assert (await open_search.search_news_open("Senate appropriations")).status == status


@pytest.mark.asyncio
async def test_requests_are_spaced_but_a_slow_answer_does_not_block_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[float] = []

    async def get_json(*_: Any) -> Any:
        started.append(time.monotonic())
        await asyncio.sleep(0.5)
        return {"articles": [_ARTICLE]}

    monkeypatch.setattr(open_search, "_GDELT_SPACING_S", 0.1)
    monkeypatch.setattr(open_search, "_gdelt", open_search._Turnstile())
    monkeypatch.setattr(open_search, "_get_json", get_json)
    begun = time.monotonic()
    await asyncio.gather(*(open_search.search_news_open("Senate votes") for _ in range(3)))
    gaps = [later - earlier for earlier, later in itertools.pairwise(started)]
    assert all(0.09 <= gap < 0.4 for gap in gaps)
    assert time.monotonic() - begun < 1.2


@pytest.mark.asyncio
async def test_a_queue_for_gdelt_ends_before_the_tool_times_out(
    answers: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(open_search, "_GDELT_SPACING_S", 60.0)
    monkeypatch.setattr(open_search, "_GDELT_BUDGET_S", 0.05)
    answers["gdelt"] = [{"articles": [_ARTICLE]}]
    answers["wikipedia"] = [{"query": {"search": [_PORTAL_DAY]}}]
    assert (await open_search.search_news_open("Senate votes")).method == "gdelt"
    assert (await open_search.search_news_open("Senate votes")).method == "current_events"


def test_every_path_fits_inside_the_tool_timeout() -> None:
    """GDELT's budget and both fallback searches, each at its own limit."""
    (news,) = [tool for tool in _with_working_search([]) if tool.name == "search_news"]
    assert news.timeout_s is not None
    assert news.timeout_s > open_search._GDELT_BUDGET_S + 2 * open_search._HTTP_TIMEOUT_S


@pytest.mark.asyncio
async def test_a_name_too_short_for_gdelt_still_reaches_the_fallback(answers: dict[str, list[Any]]) -> None:
    answers["wikipedia"] = [{"query": {"search": [_PORTAL_DAY]}}]
    assert (await open_search.search_news_open("AI")).method == "current_events"


@pytest.mark.asyncio
async def test_the_fallback_stops_at_an_error_and_searches_only_the_portal(monkeypatch: pytest.MonkeyPatch) -> None:
    namespaces: list[str | None] = []

    async def get_json(url: str, params: dict[str, str]) -> Any:
        if url == open_search.GDELT_URL:
            return {}
        namespaces.append(params.get("srnamespace"))
        raise open_search.OpenSearchError("HTTP 500")

    monkeypatch.setattr(open_search, "_gdelt", open_search._Turnstile())
    monkeypatch.setattr(open_search, "_get_json", get_json)
    assert (await open_search.search_news_open("Senate votes")).status == "empty"
    assert namespaces == ["100"]


@pytest.mark.asyncio
async def test_wikipedia_links_survive_odd_titles(answers: dict[str, list[Any]]) -> None:
    hits = [{"title": "Who? #1 (100% film)", "timestamp": "2026-12-01T00", "snippet": "a &amp; b"}, {"snippet": "?"}]
    answers["wikipedia"] = [{"query": {"search": hits}}, []]
    outcome = await open_search.search_wikipedia("who")
    assert "https://en.wikipedia.org/wiki/Who%3F_%231_(100%25_film)\n  a & b" in outcome.content_markdown
    assert outcome.method == "wikipedia"
    assert (await open_search.search_wikipedia("who")).status == "empty"


def _reply(content: str | None, *, call: str | None = None) -> dict[str, Any]:
    calls = [{"id": "1", "function": {"name": call, "arguments": "{}"}}] if call else []
    message = {"content": content, "tool_calls": calls}
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "blind"), [("error", True), ("ok", False)])
async def test_a_report_with_nothing_read_is_sent_back_once_then_logged_as_an_error(
    status: str, blind: bool, caplog: pytest.LogCaptureFixture
) -> None:
    async def search(**_: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="x", status=status)

    replies = [_reply(None, call="search"), _reply("A confident report."), _reply("Still nothing read.")]
    asked: list[int] = []

    async def llm(messages: list[dict[str, Any]], _tools: Any) -> dict[str, Any]:
        asked.append(len(messages))
        return replies[len(asked) - 1]

    with caplog.at_level(logging.WARNING):
        result = await run_agentic_loop("s", "u", [tool_spec("search", search)], loop_config(), llm_call=llm)
    assert result.telemetry.stop_reason == "report"
    assert len(asked) == (3 if blind else 2)
    assert ("Still nothing read." if blind else "A confident report.") in result.findings_markdown
    assert sum("RESEARCH_NO_EVIDENCE" in record.message for record in caplog.records) == int(blind)


async def _session(
    replies: list[Any], tool: str, status: str, *, briefing: bool = True, budget: int = 14
) -> tuple[LoopResult, int]:
    """Run scripted model turns against one tool. An exception in the script is raised by the model call."""
    asked = 0

    async def handler(**_: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="x", status=status)

    async def llm(*_: Any) -> dict[str, Any]:
        nonlocal asked
        reply = replies[asked]
        asked += 1
        if isinstance(reply, Exception):
            raise reply
        return reply

    config = dataclasses.replace(loop_config(max_tool_calls=budget), has_briefing=briefing)
    result = await run_agentic_loop("s", "u", [tool_spec(tool, handler)], config, llm_call=llm)
    return result, asked


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [RuntimeError("model died"), _reply("")])
async def test_the_first_report_is_kept_when_the_extra_turn_gives_none(second: Any) -> None:
    result, asked = await _session([_reply(None, call="search"), _reply("First report."), second], "search", "error")
    assert asked == 3
    assert "First report." in result.findings_markdown
    assert "Partial findings" not in result.findings_markdown
    assert _fallback_reason(result.telemetry) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("second", [RuntimeError("model died"), _reply("")])
async def test_a_report_made_without_any_tool_is_not_replaced_by_an_empty_fallback(second: Any) -> None:
    result, _ = await _session([_reply("First report."), second], "search", "ok", briefing=False)
    assert "First report." in result.findings_markdown
    assert _fallback_reason(result.telemetry) is None


@pytest.mark.asyncio
async def test_an_attempt_the_fallback_will_replace_raises_no_alarm(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        result, _ = await _session([RuntimeError("model died")], "search", "ok", briefing=False)
    assert _fallback_reason(result.telemetry) == "error"
    assert not any("RESEARCH_NO_EVIDENCE" in record.message for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "status", "briefing", "blind"),
    [
        ("run_python", "ok", False, True),
        ("run_python", "ok", True, False),
        ("search", "empty", True, True),
        ("search", "ok", False, False),
    ],
)
async def test_what_counts_as_blind(
    tool: str, status: str, briefing: bool, blind: bool, caplog: pytest.LogCaptureFixture
) -> None:
    replies = [_reply(None, call=tool), _reply("Report."), _reply("Report.")]
    with caplog.at_level(logging.WARNING):
        _, asked = await _session(replies, tool, status, briefing=briefing)
    assert asked == (3 if blind else 2)
    assert any("RESEARCH_NO_EVIDENCE" in record.message for record in caplog.records) == blind


@pytest.mark.asyncio
@pytest.mark.parametrize("briefing", [True, False])
async def test_answering_at_once_is_blind_only_without_a_briefing(
    briefing: bool, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        _, asked = await _session([_reply("Report.")] * 2, "search", "ok", briefing=briefing)
    assert asked == (1 if briefing else 2)
    assert any("RESEARCH_NO_EVIDENCE" in record.message for record in caplog.records) == (not briefing)


@pytest.mark.asyncio
async def test_a_session_out_of_budget_is_not_sent_back(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        _, asked = await _session([_reply(None, call="search"), _reply("Report.")], "search", "error", budget=1)
    assert asked == 2
    assert any("RESEARCH_NO_EVIDENCE" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_every_search_tool_is_counted(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        await _session([_reply(None, call="search_wikipedia"), _reply("Report.")], "search_wikipedia", "ok")
    assert any("searches=1" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_a_paid_search_with_no_results_is_not_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    async def nothing(*_: Any) -> list[Any]:
        return []

    for name in ("ASKNEWS_CLIENT_ID", "ASKNEWS_SECRET", "EXA_API_KEY"):
        monkeypatch.setenv(name, "key")
    monkeypatch.setattr(tools, "_call_asknews_search", nothing)
    monkeypatch.setattr(tools, "_call_exa_search", nothing)
    assert (await tools.search_news("x")).status == "empty"
    assert (await tools.search_web("x")).status == "empty"


def test_running_out_of_asknews_credits_is_not_evidence() -> None:
    outcome = _asknews_disabled_outcome()
    assert outcome.status == "error"
    assert "search_web" not in outcome.content_markdown


@pytest.mark.asyncio
async def test_a_report_from_the_briefing_alone_is_left_alone(caplog: pytest.LogCaptureFixture) -> None:
    async def llm(*_: Any) -> dict[str, Any]:
        return _reply("The briefing settles it.")

    with caplog.at_level(logging.WARNING):
        result = await run_agentic_loop("s", "u", [], loop_config(), llm_call=llm)
    assert result.telemetry.steps == 1
    assert not [record for record in caplog.records if "RESEARCH_" in record.message]
