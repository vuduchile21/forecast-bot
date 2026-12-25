"""Agent tracing: a tool that reports failure is a failed span, and nothing is sent or captured by default."""

from __future__ import annotations

import logging
from typing import Any

import pytest
import sentry_sdk
from sentry_sdk.envelope import Envelope
from sentry_sdk.transport import Transport

from metaculus_bot import agent_tracing
from metaculus_bot.research.agentic.loop import _execute_one_tool_call
from metaculus_bot.research.agentic.loop_state import _ToolCall
from metaculus_bot.research.agentic.types import ToolOutcome
from tests.agentic_fakes import loop_config, tool_spec


class _FakeSpan:
    def __init__(self, name: str, attributes: dict[str, Any]) -> None:
        self.name, self.attributes, self.status = name, dict(attributes), "ok"

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def __enter__(self) -> _FakeSpan:
        return self

    def __exit__(self, *_: object) -> None:
        return None


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> list[_FakeSpan]:
    started: list[_FakeSpan] = []

    def start_span(*, name: str, attributes: dict[str, Any]) -> _FakeSpan:
        started.append(_FakeSpan(name, attributes))
        return started[-1]

    monkeypatch.setattr(sentry_sdk, "start_span", start_span)
    return started


async def _call(outcome: ToolOutcome) -> None:
    async def handler(**_: Any) -> ToolOutcome:
        return outcome

    await _execute_one_tool_call(
        _ToolCall("c1", "search_web", '{"query": "private words"}'),
        {"search_web": tool_spec("search_web", handler)},
        loop_config(),
    )


@pytest.mark.asyncio
async def test_failure_returned_as_text_is_a_failed_span(spans: list[_FakeSpan]) -> None:
    await _call(ToolOutcome(content_markdown="no key", status="error", method="search"))
    assert spans[0].name == "execute_tool search_web"
    assert spans[0].status == "error"
    assert spans[0].attributes["error.type"] == "error"


@pytest.mark.asyncio
async def test_success_stays_ok_and_content_is_off_by_default(
    spans: list[_FakeSpan], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(agent_tracing.SENTRY_CAPTURE_CONTENT_ENV, raising=False)
    await _call(ToolOutcome(content_markdown="secret result"))
    assert spans[0].status == "ok"
    assert not any("private words" in str(v) or "secret result" in str(v) for v in spans[0].attributes.values())


def test_a_logged_error_opens_an_issue(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    class Capture(Transport):
        def capture_envelope(self, envelope: Envelope) -> None:
            sent.extend(str(item.type) for item in envelope.items)

    monkeypatch.setenv(agent_tracing.SENTRY_DSN_ENV, "https://key@example.invalid/1")
    try:
        assert agent_tracing.init_tracing(environment="test", transport=Capture)
        logging.getLogger("some.module").error("nothing was read")
        sentry_sdk.flush()
    finally:
        sentry_sdk.get_global_scope().set_client(None)
    assert "event" in sent


def test_no_dsn_means_no_sentry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(agent_tracing.SENTRY_DSN_ENV, raising=False)
    assert agent_tracing.init_tracing(environment="test") is False
