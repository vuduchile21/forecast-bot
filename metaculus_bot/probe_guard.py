"""QA5 N-14: probe and preview tools never touch a live competition question.

Tournament rules (re-checked Dec 15): one forecast per question, no preview-then-modify. A probe that forecasts an
open or upcoming tournament question previews exactly what the bot would post, so every probe/preview entry point
calls ``refuse_live_competition_question`` on each question it loads, before any model call.

A question counts as live unless it is CLOSED or RESOLVED and its close time has passed. It counts as competition
unless its only tournament is the bot testing area; a question whose tournaments are unknown counts as
competition (fail shut).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from forecasting_tools.data_models.questions import QuestionState

TEST_AREA_SLUG = "bot-testing-area"  # metaculus_bot.cli.TEST_AREA_SLUG; keep in step


class LiveCompetitionQuestionError(RuntimeError):
    """A probe or preview tool was pointed at an open or upcoming competition question."""


def is_live(question: Any, now: datetime | None = None) -> bool:
    now = now or datetime.now(UTC)
    state = getattr(question, "state", None)
    close = getattr(question, "close_time", None)
    if state not in (QuestionState.CLOSED, QuestionState.RESOLVED):
        return True
    if close is None:
        return True
    close = close if close.tzinfo else close.replace(tzinfo=UTC)
    return close > now


def is_competition(question: Any) -> bool:
    slugs = [s for s in (getattr(question, "tournament_slugs", None) or []) if s]
    return not slugs or any(s != TEST_AREA_SLUG for s in slugs)


def refuse_live_competition_question(question: Any, now: datetime | None = None) -> None:
    if is_live(question, now) and is_competition(question):
        raise LiveCompetitionQuestionError(
            f"question {getattr(question, 'id_of_question', '?')} (post {getattr(question, 'id_of_post', '?')}) is "
            "open or upcoming in a competition: probes and previews run only on closed or resolved questions"
        )
