"""The shared model transport: every LLM call of a run goes through ``guarded_acompletion`` (QA5 N-13, N-14).

The repo's model calls reach litellm through two module-level names: forecasting-tools' ``general_llm.acompletion``
(every ``GeneralLlm``: the ensemble, the floor, M3's checker, research digests) and the agentic research loop's
``research.agentic.llm.acompletion`` (plus ft's ``aresponses`` and litellm's own attributes, which the backtest
uses). ``install_transport_guard`` replaces each with one guard, so the checks below
run before EVERY model call, research included, whatever entry point started the process:

- QA5 N-13 per-question hard cap: no question bills more than ``QUESTION_MAX_SPEND_USD`` (the question is the
  ``current_question`` context variable the forecaster sets per question). Checked before each call.
- QA5 N-13 season ceiling: once the active governor's ``remaining_usd()`` (min of the key's own remaining and
  ``SEASON_MAX_SPEND`` - spent) is 0, no further paid call goes out.
- Actual billed usage is read off each response (``usage.cost``) and booked to the question and the governor.
- QA5 N-14 / QA1-06: donated key only. A call that is not an ``openrouter/`` slug billed to the donated key is
  refused (``NonDonatedKeyError``): the personal-key fallback, direct Anthropic and Mantic cannot spend.

Refusals raise ``SpendCapError``; the forecaster's never-skip layer then falls through to the deterministic prior.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import threading
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

import litellm
from forecasting_tools.ai_models import general_llm as ft_general_llm

from metaculus_bot.constants import (
    OAI_ANTH_OPENROUTER_KEY_ENV,
    QUESTION_MAX_SPEND_DEFAULT_USD,
    QUESTION_MAX_SPEND_ENV,
)
from metaculus_bot.cost_governor import active_governor
from metaculus_bot.research.agentic import llm as agentic_llm

logger = logging.getLogger(__name__)

current_question: ContextVar[int | None] = ContextVar("current_question", default=None)

_GUARD_SENTINEL = "_metaculus_transport_guard"
_LOCK = threading.Lock()
_SPEND_BY_QUESTION: dict[int, float] = {}
_RUN_ACTUAL_USD: list[float] = [0.0]


class SpendCapError(RuntimeError):
    """A hard spend cap (per question or season) refused a model call before it was sent."""


class NonDonatedKeyError(RuntimeError):
    """QA5 N-14 / QA1-06: a model call that would not bill the donated OpenRouter key was refused before sending."""


def check_donated_key_only(kwargs: dict[str, Any]) -> None:
    """Only ``openrouter/...`` slugs with the donated key (``OAI_ANTH_OPENROUTER_KEY``) may be sent.

    This is the hard disable for the personal OpenRouter fallback, the direct Anthropic route and Mantic's personal
    keys: none of them can pass it, whatever any environment variable says. A keyless call is refused too (litellm
    would read the personal ``OPENROUTER_API_KEY`` from the environment).
    """
    model = str(kwargs.get("model") or "")
    donated = os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV, "").strip()
    api_key = kwargs.get("api_key")
    if not model.startswith("openrouter/") or not donated or api_key != donated:
        reason = "not_openrouter" if not model.startswith("openrouter/") else "not_the_donated_key"
        logger.error("TRANSPORT_REFUSED: model=%s reason=%s", model or "?", reason)
        raise NonDonatedKeyError(f"model call refused ({reason}): only the donated OpenRouter key may be spent")


def question_max_spend_usd() -> float:
    raw = os.getenv(QUESTION_MAX_SPEND_ENV, "").strip()
    if not raw:
        return QUESTION_MAX_SPEND_DEFAULT_USD
    try:
        value = float(raw)
    except ValueError:
        logger.error(
            "TRANSPORT_CONFIG: %s=%r is not a number; the cap is 0 (no paid call)", QUESTION_MAX_SPEND_ENV, raw
        )
        return 0.0
    return value if math.isfinite(value) else 0.0


def question_spend(question_id: int) -> float:
    with _LOCK:
        return _SPEND_BY_QUESTION.get(question_id, 0.0)


def run_actual_spend_usd() -> float:
    with _LOCK:
        return _RUN_ACTUAL_USD[0]


def reset_transport_ledger() -> None:
    with _LOCK:
        _SPEND_BY_QUESTION.clear()
        _RUN_ACTUAL_USD[0] = 0.0


def billed_usd(response: Any) -> float:
    """The billed cost off a litellm response: OpenRouter's ``usage.cost``, else litellm's own ``response_cost``."""
    usage = getattr(response, "usage", None)
    cost: Any = None
    if usage is not None:
        cost = usage.get("cost") if hasattr(usage, "get") else getattr(usage, "cost", None)
    if cost is None:
        cost = (getattr(response, "_hidden_params", None) or {}).get("response_cost")
    try:
        value = float(cost) if cost is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def check_spend_caps() -> None:
    """Raise SpendCapError when the current question or the season has no room for another call."""
    qid = current_question.get()
    if qid is not None:
        cap = question_max_spend_usd()
        spent = question_spend(qid)
        if spent >= cap:
            logger.error("QUESTION_SPEND_CAP: question=%s spent=%.4f cap=%.4f; call refused", qid, spent, cap)
            raise SpendCapError(f"question {qid}: spend {spent:.4f} reached its hard cap {cap:.4f}")
    governor = active_governor()
    if governor is not None and governor.season_cap_reached():
        logger.error("SEASON_SPEND_CAP: remaining=0; call refused")
        raise SpendCapError("the season spend ceiling is reached")


def record_usage(response: Any) -> float:
    usd = billed_usd(response)
    if usd <= 0:
        return 0.0
    qid = current_question.get()
    with _LOCK:
        _RUN_ACTUAL_USD[0] += usd
        if qid is not None:
            _SPEND_BY_QUESTION[qid] = _SPEND_BY_QUESTION.get(qid, 0.0) + usd
    governor = active_governor()
    if governor is not None:
        governor.record_actual_usage(usd)
        if qid is not None:
            governor.record_spend(qid, usd)
    return usd


def guard(original: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Wrap an ``acompletion`` so every call is checked first and its billed usage booked after."""
    if getattr(original, _GUARD_SENTINEL, False):
        return original

    @functools.wraps(original)
    async def guarded_acompletion(*args: Any, **kwargs: Any) -> Any:
        check_donated_key_only(kwargs)
        check_spend_caps()
        response = await original(*args, **kwargs)
        record_usage(response)
        return response

    setattr(guarded_acompletion, _GUARD_SENTINEL, True)
    return guarded_acompletion


# Every name a model call is made through: (module, attribute). forecasting-tools binds acompletion and aresponses
# at import; the agentic loop binds acompletion; the backtest calls litellm.acompletion by attribute.
_SEAMS: tuple[tuple[Any, str], ...] = (
    (ft_general_llm, "acompletion"),
    (ft_general_llm, "aresponses"),
    (agentic_llm, "acompletion"),
    (litellm, "acompletion"),
    (litellm, "aresponses"),
)


def install_transport_guard() -> None:
    """Route every model-call seam through the guard. Idempotent; call at every entry point's start."""
    for module, name in _SEAMS:
        setattr(module, name, guard(getattr(module, name)))


def transport_guard_installed() -> bool:
    return all(getattr(getattr(module, name), _GUARD_SENTINEL, False) for module, name in _SEAMS)
