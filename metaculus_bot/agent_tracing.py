"""Sentry Agent Tracing for the forecasting agent. Does nothing unless ``SENTRY_DSN`` is set.

Three span kinds, named the way Sentry's agent views expect them:

    invoke_agent research_loop / forecaster
    |- chat <model>            one per model request, retries included
    `- execute_tool <tool>     one per tool call

The tool span's status comes from ``ToolOutcome.status``, not from exceptions. The bot never lets a tool raise:
every failure becomes text for the model, so an exception-based span would be green for a tool that is dead.

Prompts, tool arguments and results are sent only with ``SENTRY_CAPTURE_CONTENT=true``. Otherwise nothing written by
the model or read by a tool leaves the run, crash reports included: stack-frame variables are never collected, and
exception text, log arguments and breadcrumbs are dropped, because a forecast for an open question must stay private.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import sentry_sdk
import sentry_sdk.traces
from sentry_sdk.integrations.atexit import AtexitIntegration
from sentry_sdk.integrations.dedupe import DedupeIntegration
from sentry_sdk.integrations.excepthook import ExcepthookIntegration
from sentry_sdk.integrations.logging import LoggingIntegration

if TYPE_CHECKING:
    from metaculus_bot.research.agentic.types import LoopTelemetry

logger = logging.getLogger(__name__)

SENTRY_DSN_ENV = "SENTRY_DSN"
SENTRY_CAPTURE_CONTENT_ENV = "SENTRY_CAPTURE_CONTENT"
_CONTENT_MAX_CHARS = 6000
_OK_STATUSES = frozenset({"ok"})
# RESEARCH_NO_EVIDENCE and its like open the message, or follow a "%s" prefix.
_EVENT_MARKER = re.compile(r"(?:%s)?([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+):")

_agent_name: ContextVar[str | None] = ContextVar("agent_tracing_agent_name", default=None)
_conversation: ContextVar[str | None] = ContextVar("agent_tracing_conversation", default=None)


def _strip_content(event: Any, _hint: Any) -> Any:
    """Keep what failed and where; drop every string the model, a tool or a prompt could have written."""
    if _capture_content():
        return event
    for exception in (event.get("exception") or {}).get("values") or []:
        exception.pop("value", None)
    # An f-string's log message is its content, so only the leading event marker survives.
    entry = event.pop("logentry", None)
    if entry:
        marker = _EVENT_MARKER.match(str(entry.get("message", "")))
        name = marker.group(1) if marker else f"error logged by {event.get('logger', 'unknown')}"
        event["logentry"] = {"message": name}
    for key in ("breadcrumbs", "extra", "message"):
        event.pop(key, None)
    return event


def _keep_log(log: Any, _hint: Any) -> Any:
    return log if _capture_content() else None


def init_tracing(*, environment: str, **options: Any) -> bool:
    """Start Sentry when a DSN is present.

    Every span is written by hand. The SDK's default integrations stay off: they would record each HTTP request with
    its query string and send trace headers to the sites the bot reads.
    """
    dsn = os.getenv(SENTRY_DSN_ENV, "").strip()
    if not dsn:
        return False
    try:
        _start_client(dsn, environment, options)
    except ValueError as exc:
        # Tracing must never stop a forecast, and the message would repeat the DSN.
        logger.warning("SENTRY_DISABLED: %s", type(exc).__name__)
        return False
    return True


def _start_client(dsn: str, environment: str, options: dict[str, Any]) -> None:
    sentry_sdk.init(
        dsn=dsn,
        environment=environment,
        traces_sample_rate=1.0,
        default_integrations=False,
        auto_enabling_integrations=False,
        integrations=[
            # SDK 3 opens no issue for a logged error unless event_level is set.
            LoggingIntegration(level=logging.WARNING, event_level=logging.ERROR, breadcrumb_level=None),
            ExcepthookIntegration(),
            DedupeIntegration(),
            AtexitIntegration(callback=lambda _pending, _timeout: None),
        ],
        data_collection={"stack_frame_variables": False, "user_info": False},
        trace_propagation_targets=[],
        before_send=_strip_content,
        before_send_log=_keep_log,
        **options,
    )


def _capture_content() -> bool:
    return os.getenv(SENTRY_CAPTURE_CONTENT_ENV, "").strip().lower() == "true"


def _clip(text: str) -> str:
    return text if len(text) <= _CONTENT_MAX_CHARS else f"{text[:_CONTENT_MAX_CHARS]}... [{len(text)} chars]"


def _get(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


@contextmanager
def _start(operation: str, target: str, attributes: dict[str, Any]) -> Iterator[Any]:
    """One span on its own scope, so calls running side by side nest under their parent and not under each other."""
    merged = {
        "sentry.op": f"gen_ai.{operation}",
        "gen_ai.operation.name": operation,
        "gen_ai.agent.name": _agent_name.get(),
        "gen_ai.conversation.id": _conversation.get(),
        **attributes,
    }
    with (
        sentry_sdk.new_scope(),
        sentry_sdk.start_span(
            name=f"{operation} {target}", attributes={key: value for key, value in merged.items() if value is not None}
        ) as span,
    ):
        yield span


@contextmanager
def conversation(conversation_id: str) -> Iterator[None]:
    """Group every span of one question, research and forecast alike, under one conversation and one trace."""
    token = _conversation.set(conversation_id)
    try:
        with sentry_sdk.isolation_scope():
            sentry_sdk.traces.new_trace()
            yield
    finally:
        _conversation.reset(token)


@contextmanager
def agent_span(name: str, model: str) -> Iterator[Any]:
    token = _agent_name.set(name)
    try:
        with _start("invoke_agent", name, {"gen_ai.request.model": model}) as span:
            yield span
    finally:
        _agent_name.reset(token)


@contextmanager
def chat_span(model: str, *, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> Iterator[Any]:
    attributes: dict[str, Any] = {
        "gen_ai.request.model": model,
        "gen_ai.provider.name": os.getenv("SENTRY_GEN_AI_PROVIDER") or "openrouter",
        "bot.messages": len(messages),
        "bot.tools_offered": len(tools or []),
    }
    if tools and _capture_content():
        attributes["gen_ai.tool.definitions"] = json.dumps([tool["function"]["name"] for tool in tools])
    if messages and _capture_content():
        last = messages[-1]
        content = last.get("content")
        text = content if isinstance(content, str) else json.dumps(content, default=str)
        attributes["gen_ai.input.messages"] = json.dumps(
            [{"role": last["role"], "parts": [{"type": "text", "content": _clip(text)}]}]
        )
    with _start("chat", model, attributes) as span:
        yield span


def record_response(span: Any, response: Any) -> None:
    """Token usage and the finish reason off an OpenAI-shaped response. Cached tokens are a subset of the input."""
    usage = _get(response, "usage")
    prompt, completion = _get(usage, "prompt_tokens") or 0, _get(usage, "completion_tokens") or 0
    span.set_attribute("gen_ai.usage.input_tokens", prompt)
    span.set_attribute("gen_ai.usage.output_tokens", completion)
    span.set_attribute("gen_ai.usage.total_tokens", prompt + completion)
    cached = _get(_get(usage, "prompt_tokens_details"), "cached_tokens")
    if cached:
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", cached)
    if response_model := _get(response, "model"):
        span.set_attribute("gen_ai.response.model", str(response_model))
    choices = _get(response, "choices") or []
    if not choices:
        return
    span.set_attribute("gen_ai.response.finish_reasons", json.dumps([_get(choices[0], "finish_reason")]))
    if not _capture_content():
        return
    message = _get(choices[0], "message")
    parts: list[dict[str, Any]] = []
    if reasoning := _get(message, "reasoning_content"):
        parts.append({"type": "reasoning", "content": _clip(str(reasoning))})
    if content := _get(message, "content"):
        parts.append({"type": "text", "content": _clip(str(content))})
    for call in _get(message, "tool_calls") or []:
        function = _get(call, "function")
        parts.append(
            {
                "type": "tool_call",
                "id": _get(call, "id"),
                "name": _get(function, "name"),
                "arguments": _clip(str(_get(function, "arguments"))),
            }
        )
    span.set_attribute("gen_ai.output.messages", json.dumps([{"role": "assistant", "parts": parts}]))


@contextmanager
def tool_span(name: str, arguments: str, *, offered: bool = True) -> Iterator[Any]:
    """One tool call. A name the bot never offered is the model's own text, so it counts as content."""
    if not offered and not _capture_content():
        name = "unknown_tool"
    attributes: dict[str, Any] = {"gen_ai.tool.name": name}
    if _capture_content():
        attributes["gen_ai.tool.call.arguments"] = _clip(arguments)
    with _start("execute_tool", name, attributes) as span:
        yield span


def record_tool_outcome(span: Any, *, status: str, method: str, content: str) -> None:
    """Mark the span failed when the tool reported failure, whether or not anything raised."""
    span.set_attribute("bot.tool.status", status)
    span.set_attribute("bot.tool.method", method or "none")
    span.set_attribute("bot.tool.result_chars", len(content))
    if _capture_content():
        span.set_attribute("gen_ai.tool.call.result", _clip(content))
    if status not in _OK_STATUSES:
        span.status = "error"
        span.set_attribute("error.type", status)
        if _capture_content():
            span.set_attribute("sentry.status.message", content[:300])


def record_evidence(span: Any, telemetry: LoopTelemetry) -> None:
    """What the agent had to go on: lookups that returned something, and which named sources any of them returned."""
    final = telemetry.final_sources
    receipts = list(final.values())
    span.set_attribute("bot.evidence_calls", telemetry.evidence_calls)
    span.set_attribute("bot.sources.named", len(receipts))
    for receipt in ("opened", "seen", "recalled", "none"):
        span.set_attribute(f"bot.sources.{receipt}", receipts.count(receipt))
    span.set_attribute("bot.sources.none_in_draft", list(telemetry.draft_sources.values()).count("none"))
    span.set_attribute("bot.sources.dated_ahead", len(telemetry.sources_dated_ahead))
    span.set_attribute("bot.sources.date_not_seen", len(telemetry.sources_date_not_seen))
    if _capture_content():
        span.set_attribute("bot.sources.unbacked", ", ".join(name for name, kind in final.items() if kind == "none"))
