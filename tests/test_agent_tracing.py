"""Agent tracing: a tool that reports failure is a failed span, and nothing is sent or captured by default."""

from __future__ import annotations

import asyncio
import http.client
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
import sentry_sdk
from sentry_sdk.envelope import Envelope
from sentry_sdk.transport import Transport

from metaculus_bot import agent_tracing, cli
from metaculus_bot.forecaster import ContinuationForecaster
from metaculus_bot.research.agentic import llm
from metaculus_bot.research.agentic.loop import _execute_one_tool_call
from metaculus_bot.research.agentic.loop_state import _ToolCall
from metaculus_bot.research.agentic.types import ContinuationContext, ToolOutcome
from tests.agentic_fakes import loop_config, tool_spec

SECRET = "private words"


class _Sent:
    """Everything the SDK would have put on the wire."""

    def __init__(self) -> None:
        self.items: list[tuple[str, Any]] = []

    def payload(self) -> str:
        sentry_sdk.flush()
        return json.dumps(self.items, default=str)

    def spans(self) -> list[dict[str, Any]]:
        sentry_sdk.flush()
        return [span for kind, body in self.items if kind == "span" for span in body["items"]]

    def events(self) -> list[dict[str, Any]]:
        sentry_sdk.flush()
        return [body for kind, body in self.items if kind == "event"]


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Sent]:
    wire = _Sent()

    class Capture(Transport):
        def capture_envelope(self, envelope: Envelope) -> None:
            wire.items.extend((str(item.type), json.loads(item.payload.get_bytes())) for item in envelope.items)

    monkeypatch.setenv(agent_tracing.SENTRY_DSN_ENV, "https://key@example.invalid/1")
    monkeypatch.delenv(agent_tracing.SENTRY_CAPTURE_CONTENT_ENV, raising=False)
    assert agent_tracing.init_tracing(environment="test", transport=Capture)
    yield wire
    sentry_sdk.get_global_scope().set_client(None)


def _attributes(span: dict[str, Any]) -> dict[str, Any]:
    return {key: attribute["value"] for key, attribute in span["attributes"].items()}


async def _call(outcome: ToolOutcome, name: str = "search_web") -> None:
    async def handler(**_: Any) -> ToolOutcome:
        await asyncio.sleep(0.01)
        return outcome

    await _execute_one_tool_call(
        _ToolCall("c1", name, json.dumps({"query": SECRET})), {name: tool_spec(name, handler)}, loop_config()
    )


def _response() -> dict[str, Any]:
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 7,
        "total_tokens": 107,
        "prompt_tokens_details": {"cached_tokens": 60},
    }
    choice = {"message": {"role": "assistant", "content": SECRET}, "finish_reason": "stop"}
    return {"model": "served-model", "choices": [choice], "usage": usage}


@pytest.mark.asyncio
async def test_failure_returned_as_text_is_a_failed_span(sent: _Sent) -> None:
    await _call(ToolOutcome(content_markdown="no key", status="error", method="search"))
    (span,) = sent.spans()
    assert span["name"] == "execute_tool search_web"
    assert span["status"] == "error"
    assert _attributes(span)["error.type"] == "error"
    assert _attributes(span)["gen_ai.tool.name"] == "search_web"


@pytest.mark.asyncio
async def test_success_is_an_ok_span(sent: _Sent) -> None:
    await _call(ToolOutcome(content_markdown="result"))
    assert sent.spans()[0]["status"] == "ok"


@pytest.mark.asyncio
async def test_content_is_sent_only_when_asked_for(sent: _Sent, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(agent_tracing.SENTRY_CAPTURE_CONTENT_ENV, "true")
    await _call(ToolOutcome(content_markdown="result"))
    assert SECRET in sent.payload()


@pytest.mark.asyncio
async def test_nothing_written_by_the_model_leaves_by_default(sent: _Sent) -> None:
    """Spans, logs, and an error raised, logged with arguments, logged as an f-string, or logged while in a frame."""
    messages = [{"role": "user", "content": SECRET}]
    await _call(ToolOutcome(content_markdown=SECRET, status="error"))
    log = logging.getLogger("some.module")
    with agent_tracing.chat_span("m", messages=messages, tools=None) as span:
        agent_tracing.record_response(span, _response())
    log.warning("breadcrumb %s", SECRET)
    log.error("%sRESEARCH_NO_EVIDENCE: why=%s", SECRET, SECRET)
    log.error(f"broke on {SECRET}")
    try:
        raise ValueError(SECRET)
    except ValueError:
        log.exception("failed on %s", SECRET)
    with pytest.raises(RuntimeError), agent_tracing.agent_span("research_loop", "m"):
        raise RuntimeError(SECRET)
    events = sent.events()
    assert [event["logentry"]["message"] for event in events] == [
        "RESEARCH_NO_EVIDENCE",
        "error logged by some.module",
        "error logged by some.module",
    ]
    assert events[2]["exception"]["values"][0]["type"] == "ValueError"
    assert len(sent.spans()) == 3
    assert SECRET not in sent.payload()


@pytest.mark.asyncio
async def test_token_counts_land_in_their_own_fields(sent: _Sent) -> None:
    with (
        agent_tracing.conversation("q-1"),
        agent_tracing.agent_span("forecaster", "asked-model"),
        agent_tracing.chat_span("asked-model", messages=[], tools=None) as span,
    ):
        agent_tracing.record_response(span, _response())
    chat, agent = sent.spans()
    seen = _attributes(chat)
    assert seen["gen_ai.usage.input_tokens"] == 100
    assert seen["gen_ai.usage.output_tokens"] == 7
    assert seen["gen_ai.usage.cache_read.input_tokens"] == 60
    assert seen["gen_ai.response.model"] == "served-model"
    for span_ in (chat, agent):
        assert _attributes(span_)["gen_ai.agent.name"] == "forecaster"
        assert _attributes(span_)["gen_ai.conversation.id"] == "q-1"


@pytest.mark.asyncio
async def test_calls_made_side_by_side_are_siblings(sent: _Sent) -> None:
    with agent_tracing.agent_span("research_loop", "m"):
        await asyncio.gather(*(_call(ToolOutcome(content_markdown="x"), name) for name in ("a", "b", "c")))
        await _call(ToolOutcome(content_markdown="x"), "later")
    spans = {span["name"]: span for span in sent.spans()}
    root = spans.pop("invoke_agent research_loop")
    assert {span["parent_span_id"] for span in spans.values()} == {root["span_id"]}
    assert len(spans) == 4


@pytest.mark.asyncio
async def test_the_bot_makes_the_calls_that_are_traced(sent: _Sent, monkeypatch: pytest.MonkeyPatch) -> None:
    """The transport is the seam: dropping the span or the usage from it would leave every trace empty."""

    async def acompletion(**_: Any) -> dict[str, Any]:
        return _response()

    monkeypatch.setattr(llm, "acompletion", acompletion)
    await llm._call_transport(
        [{"role": "user", "content": "x"}], None, model="m", config=loop_config(), api_key=None, key_alias="test"
    )
    (chat,) = sent.spans()
    assert chat["name"].startswith("chat ")
    assert _attributes(chat)["gen_ai.usage.input_tokens"] == 100


@pytest.mark.asyncio
async def test_a_request_to_another_site_is_neither_recorded_nor_tagged(sent: _Sent) -> None:
    seen: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.update(self.headers.items())
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()

    def get() -> None:
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port)
        connection.request("GET", "/?q=private+words")
        connection.getresponse().read()
        connection.close()

    with agent_tracing.agent_span("research_loop", "m"):
        await asyncio.to_thread(get)
    server.server_close()
    assert [span["name"] for span in sent.spans()] == ["invoke_agent research_loop"]
    assert seen
    assert not {"sentry-trace", "baggage"} & {name.lower() for name in seen}


@pytest.mark.asyncio
async def test_a_tool_the_forecaster_may_not_use_is_a_failed_span(sent: _Sent) -> None:
    async def llm_call(*_: Any) -> Any:
        raise AssertionError("not reached")

    context = ContinuationContext([], [], llm_call, "m")
    reply = await ContinuationForecaster("m", context)._tool_reply(
        {"id": "1", "function": {"name": "search_news", "arguments": "{}"}}
    )
    (span,) = sent.spans()
    assert span["status"] == "error"
    assert reply["tool_call_id"] == "1"


def test_the_live_entry_point_starts_tracing_and_does_nothing_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tracing that only the practice script switched on would leave production dark."""
    started: list[str] = []

    class Stop(Exception):
        pass

    def init(*, environment: str) -> bool:
        started.append(environment)
        raise Stop

    monkeypatch.setattr(cli, "_parse_cli_args", lambda: ("test_questions", None, None))
    monkeypatch.setattr(cli, "_configure_process", lambda _mode: None)
    monkeypatch.setattr(cli, "init_tracing", init)
    with pytest.raises(Stop):
        cli._run_cli()
    assert started == ["test_questions"]


def test_a_logged_error_opens_an_issue(sent: _Sent) -> None:
    logging.getLogger("some.module").error("nothing was read")
    assert len(sent.events()) == 1


@pytest.mark.parametrize("dsn", ['"https://k@h.invalid/1"', "garbage", "https://k@h.invalid/abc"])
def test_a_broken_dsn_never_stops_the_bot(
    dsn: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(agent_tracing.SENTRY_DSN_ENV, dsn)
    assert agent_tracing.init_tracing(environment="test") is False
    assert "SENTRY_DISABLED" in caplog.text
    assert dsn not in caplog.text


@pytest.mark.asyncio
async def test_a_tool_name_the_model_made_up_is_content(sent: _Sent) -> None:
    await _execute_one_tool_call(_ToolCall("c1", f"search {SECRET}", "{}"), {}, loop_config())
    (span,) = sent.spans()
    assert span["name"] == "execute_tool unknown_tool"
    assert SECRET not in sent.payload()


def test_each_question_gets_its_own_trace(sent: _Sent) -> None:
    for question in ("q-1", "q-2"):
        with agent_tracing.conversation(question):
            for agent in ("research_loop", "forecaster"):
                with agent_tracing.agent_span(agent, "m"):
                    pass
    traces = [span["trace_id"] for span in sent.spans()]
    assert traces[0] == traces[1] != traces[2] == traces[3]


def test_an_event_carries_no_breadcrumbs_extras_or_free_message(sent: _Sent) -> None:
    sentry_sdk.add_breadcrumb(message=SECRET)
    sentry_sdk.get_current_scope().set_extra("note", SECRET)
    sentry_sdk.capture_message(SECRET)
    assert len(sent.events()) == 1
    assert SECRET not in sent.payload()


@pytest.mark.asyncio
async def test_trace_headers_go_nowhere_even_if_http_recording_is_turned_on(sent: _Sent) -> None:
    client = sentry_sdk.get_client()
    assert client.options["trace_propagation_targets"] == []
    assert {"excepthook", "atexit", "logging", "dedupe"} == set(client.integrations)


def test_no_dsn_means_no_sentry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(agent_tracing.SENTRY_DSN_ENV, raising=False)
    assert agent_tracing.init_tracing(environment="test") is False
