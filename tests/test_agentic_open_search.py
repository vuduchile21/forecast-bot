"""The loop is offered only search tools that can work, and an evidence-free session is an error."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from metaculus_bot.cli import PAID_FALLBACK_KEY_ENVS
from metaculus_bot.research.agentic import open_search
from metaculus_bot.research.agentic.loop import run_agentic_loop
from metaculus_bot.research.agentic.tools import build_gap_fill_tools
from metaculus_bot.research.agentic.types import ToolOutcome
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


def test_gdelt_terms_drop_filler_and_stay_short() -> None:
    assert open_search.gdelt_terms("latest news about the government shutdown January 2027") == "government shutdown"
    assert len(open_search.gdelt_terms("one two three four five six seven").split()) <= 4


@pytest.mark.asyncio
async def test_news_results_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(open_search, "_GDELT_SPACING_S", 0.0)
    answers: list[Any] = [
        open_search.OpenSearchError("Please limit requests"),
        {
            "articles": [
                {"title": "Senate votes", "url": "https://e.org/a", "domain": "e.org", "seendate": "20261224T1"}
            ]
        },
    ]

    async def get_json(*_: Any) -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(open_search, "_get_json", get_json)
    outcome = await open_search.search_news_open("Senate appropriations")
    assert outcome.status == "ok"
    assert "https://e.org/a" in outcome.content_markdown
    answers.append({})
    assert (await open_search.search_news_open("Senate appropriations")).status == "empty"
    answers.extend([open_search.OpenSearchError("HTTP 429")] * 3)
    assert (await open_search.search_news_open("Senate appropriations")).status == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "alerts"), [("error", 1), ("ok", 0)])
async def test_a_report_with_nothing_read_is_logged_as_an_error(
    status: str, alerts: int, caplog: pytest.LogCaptureFixture
) -> None:
    async def search(**_: Any) -> ToolOutcome:
        return ToolOutcome(content_markdown="x", status=status)

    call = {"id": "1", "function": {"name": "search", "arguments": "{}"}}
    replies = [{"content": None, "tool_calls": [call]}, {"content": "A confident report."}]

    async def llm(*_: Any) -> dict[str, Any]:
        return {"choices": [{"message": replies.pop(0), "finish_reason": "stop"}]}

    with caplog.at_level(logging.ERROR):
        result = await run_agentic_loop("s", "u", [tool_spec("search", search)], loop_config(), llm_call=llm)
    assert result.telemetry.stop_reason == "report"
    assert sum("RESEARCH_NO_EVIDENCE" in record.message for record in caplog.records) == alerts
