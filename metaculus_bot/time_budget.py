"""Per-question time budget derived from the question's own close time.

The invariant this exists to establish: **a question with workable headroom at run
start always gets its PREDICTION submitted before close.** Operator mandate — a
question lost to our own latency is a big miss and should be impossible.

Before this module, the only per-question budget was
``PER_QUESTION_WALL_CLOCK_DEADLINE`` (3510 s), a constant sized against the
*cron period* (``METACULUS_CLOSE_WINDOW_SECONDS``), not against the question's
deadline. ``close_time`` was read in exactly two places, both downstream of every
paid call: ``close_margin`` (telemetry, after submission) and ``publish_gate``
(immediately before the POST). So a question closing in 20 minutes was handed the
same 58.5-minute budget as one closing in 2029, and the full pipeline's
*configured* worst case is ~1815 s (research 1155 + fan-out 600 + publish tail) —
30 minutes. The publish gate then caught the overrun and skipped, which is
correct but converts a savable question into a forfeit plus a full ensemble's
worth of spend.

``QuestionTimeBudget`` closes that by making the deadline the smaller of the
static cap and what the close time actually allows:

    total_s = min(static_deadline_s, close_time - now - PUBLISH_RESERVE_SECONDS)

Both existing budget consumers — the forecaster fan-out's ``asyncio.wait`` cap and
the stacking-skip gate — already read a remaining-seconds number, so they become
close-aware for free. The research phase, which consumed no budget at all, reads
``research_phase_deadline_s`` and ``fast_path``.

**Two clocks, on purpose.** ``total_s`` is derived from wall clock once at intake,
because that is the only way to compare against a calendar close time; elapsed is
then measured with ``time.monotonic()``, so a clock step (NTP correction on a
GitHub runner) cannot silently lengthen or shorten a live budget.

**Gated on publishing, not on benchmarking-ness.** ``build_question_time_budget``
takes ``close_aware`` and the caller passes ``publish_reports_to_metaculus`` — the
same gate ``close_margin`` uses. Backtests forecast *resolved*
questions whose close time is in the past; deriving a budget from that would hand
every one a negative budget and skip the whole run. A non-publishing run keeps
exactly the old static budget.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import (
    PUBLISH_RESERVE_SECONDS,
    RESEARCH_PHASE_BUDGET_SHARE,
    RUN_DEADLINE_EPOCH_ENV,
    TIME_BUDGET_FAST_PATH_THRESHOLD,
    TIME_BUDGET_MIN_VIABLE_S,
)
from metaculus_bot.time_utils import _as_utc


@dataclass(frozen=True)
class QuestionTimeBudget:
    """One question's wall-clock allowance, and how it is split across stages.

    ``total_s`` can be non-positive: a question fetched at or after its close (the
    q45085 shape, fetched 22 seconds before a close) cannot be published even by
    an instant forecast, and the honest budget for it is zero. Callers check
    ``is_exhausted`` at intake rather than spending an ensemble to discover it.
    """

    total_s: float
    started_at: float
    close_time: datetime | None
    close_limited: bool
    # Final-QA fix 2: what the HARD deadlines (the close and RUN_DEADLINE_EPOCH, each less the publish reserve)
    # allow, in seconds from ``started_at`` (None: neither applies), and the static per-question cap. Both are
    # set only on a close-aware budget; without ``static_s`` the research-start rebase is a no-op.
    hard_limit_s: float | None = None
    static_s: float | None = None
    # The rebased ends (seconds from ``started_at``), written once by ``begin_research``.
    _rebased: dict[str, float] = field(default_factory=dict, compare=False, repr=False)

    def elapsed_s(self) -> float:
        """Seconds spent on this question so far (monotonic, so clock-step safe)."""
        return time.monotonic() - self.started_at

    def _end_s(self) -> float:
        return self._rebased.get("end", self.total_s)

    def remaining_s(self) -> float:
        """Seconds of budget left; goes negative once the budget is overrun."""
        return self._end_s() - self.elapsed_s()

    def begin_research(self) -> None:
        """Start the research window when the research semaphore is acquired, not at intake (final-QA fix 2).

        A question queued behind the research semaphore used to burn its research window waiting, so the
        questions past the semaphore's width lost the gap-fill loop. Rebasing is strictly safer on every
        deadline, so only the static cap moves:

        - the new end is ``min(now + static cap, hard limit)``: never past the close or the run deadline (each
          already less the publish reserve), so the close-time gate still wins;
        - the forecast keeps at least the ``1 - RESEARCH_PHASE_BUDGET_SHARE`` share of the budget it was
          granted at intake: research ends no later than ``new end - that share``;
        - research never ends earlier than it would have without the rebase.

        ``fast_path`` and ``total_s`` stay as granted at intake. Idempotent: the first call wins.
        """
        if self.static_s is None or self._rebased:
            return
        now = self.elapsed_s()
        hard = math.inf if self.hard_limit_s is None else self.hard_limit_s
        end = min(now + self.static_s, hard)
        if end <= self.total_s:
            return
        forecast_share_s = (1.0 - RESEARCH_PHASE_BUDGET_SHARE) * self.total_s
        research_end = min(now + RESEARCH_PHASE_BUDGET_SHARE * (end - now), end - forecast_share_s)
        self._rebased["end"] = end
        self._rebased["research_end"] = max(research_end, self.total_s * RESEARCH_PHASE_BUDGET_SHARE)

    @property
    def is_exhausted(self) -> bool:
        """True when no forecast can realistically land, so intake should skip.

        Two shapes fold together: a non-positive budget (fetched at or after
        close — not even an instant forecast fits, on any path), and a
        CLOSE-LIMITED budget below ``TIME_BUDGET_MIN_VIABLE_S`` — the pipeline's
        minimum viable path (primary research + one forecaster) essentially
        never completes under it, so running would spend a fast-path research
        phase and a full fan-out only for the min-forecasters guard to drop the
        question afterwards. The floor deliberately does NOT apply to the
        static budget: a deliberately tiny ``static_deadline_s`` (tests, an
        operator override) is a wall-clock experiment, not a hopeless close.
        """
        if self.total_s <= 0.0:
            return True
        return self.close_limited and self.total_s < TIME_BUDGET_MIN_VIABLE_S

    @property
    def fast_path(self) -> bool:
        """True when the window is too thin for the full pipeline's worst case.

        Compared against ``total_s`` (the budget as granted) rather than
        ``remaining_s()`` so the answer is stable for the whole question: a
        mid-question flip would run half the optional stages and degrade the
        research bundle in a way no telemetry could reconstruct.
        """
        return self.total_s < TIME_BUDGET_FAST_PATH_THRESHOLD

    def research_phase_deadline_s(self) -> float:
        """Seconds the research phase may still consume, from now.

        ONE fixed research window — ``total_s * RESEARCH_PHASE_BUDGET_SHARE``,
        anchored at the budget's start — minus what has already elapsed. The
        window is deliberately NOT re-derived as a share of what remains at each
        call: research consults this at two sequential points (the provider
        phase, then each gap-fill pass), and taking 50% of the CURRENT remaining
        at each compounds to ~75% of the budget in the worst case, leaving the
        forecaster fan-out less than its own soft deadline on exactly the
        close-limited questions this budget exists to save. With a fixed window
        the forecast is guaranteed the complementary share whatever research
        does, and any pre-research spend (a slow intake) comes out of research's
        half rather than the forecast's. Never negative: an exhausted window
        yields 0, which cancels the provider phase immediately rather than
        reporting a nonsense deadline.

        Under the static 3510 s budget the window is ~1755 s, comfortably above
        the research phase's 1155 s configured worst case, so on a roomy question
        the deadline never fires and behavior is unchanged.
        """
        research_end = self._rebased.get("research_end", self.total_s * RESEARCH_PHASE_BUDGET_SHARE)
        return max(0.0, research_end - self.elapsed_s())


def build_question_time_budget(
    question: MetaculusQuestion,
    *,
    close_aware: bool,
    static_deadline_s: float,
    now: datetime | None = None,
) -> QuestionTimeBudget:
    """Grant one question its budget at intake.

    ``static_deadline_s`` is passed in rather than read here so the caller's
    module-level ``PER_QUESTION_WALL_CLOCK_DEADLINE`` stays the single knob tests
    monkeypatch.

    ``close_aware=False`` (any non-publishing run) returns the static budget and
    does not read ``close_time`` at all — on a backtest the field holds a past date
    that means nothing to the budget, so consulting it would only invite a reader of
    the marker line to think it bound something.
    """
    started_at = time.monotonic()
    if not close_aware:
        return QuestionTimeBudget(
            total_s=static_deadline_s,
            started_at=started_at,
            close_time=None,
            close_limited=False,
        )

    moment = _as_utc(now) if now is not None else datetime.now(UTC)
    # tony-bot (03c C9): the forecast loop kills a bot run at its hard cap, so that cap is a second
    # close time. Folding it in here turns a late pickup into nostream's fast path instead of a kill.
    deadline_allows_s = run_deadline_allows_s(moment)
    static_or_run_s = static_deadline_s if deadline_allows_s is None else min(static_deadline_s, deadline_allows_s)
    run_limited = deadline_allows_s is not None and deadline_allows_s < static_deadline_s

    close_time = question.close_time
    close_utc = _as_utc(close_time) if close_time is not None else None
    if close_utc is None:
        return QuestionTimeBudget(
            total_s=static_or_run_s,
            started_at=started_at,
            close_time=None,
            close_limited=run_limited,
            hard_limit_s=deadline_allows_s,
            static_s=static_deadline_s,
        )

    close_allows_s = (close_utc - moment).total_seconds() - PUBLISH_RESERVE_SECONDS
    close_limited = close_allows_s < static_deadline_s or run_limited
    hard = close_allows_s if deadline_allows_s is None else min(close_allows_s, deadline_allows_s)
    return QuestionTimeBudget(
        total_s=min(static_or_run_s, close_allows_s),
        started_at=started_at,
        close_time=close_utc,
        close_limited=close_limited,
        hard_limit_s=hard,
        static_s=static_deadline_s,
    )


def run_deadline_allows_s(moment: datetime) -> float | None:
    """Seconds ``RUN_DEADLINE_EPOCH`` leaves after the publish reserve; None when unset or unparseable."""
    raw = os.getenv(RUN_DEADLINE_EPOCH_ENV, "").strip()
    if not raw:
        return None
    try:
        deadline = float(raw)
    except ValueError:
        return None
    return deadline - moment.timestamp() - PUBLISH_RESERVE_SECONDS


def format_time_budget_marker(question: MetaculusQuestion, budget: QuestionTimeBudget) -> str:
    """Build the per-question ``TIME_BUDGET`` marker line.

    Emitted for EVERY question, not only thin ones: the archive currently has no
    way to say how often a thin window happens, because the only close-time
    telemetry (``CLOSE_MARGIN``) is emitted after a successful submission and is
    therefore censored on exactly the questions this feature exists for.
    """
    close_repr = budget.close_time.isoformat(timespec="seconds") if budget.close_time is not None else "n/a"
    return (
        f"TIME_BUDGET: question={question.id_of_question} "
        f"budget_s={round(budget.total_s)} "
        f"close_time={close_repr} "
        f"close_limited={str(budget.close_limited).lower()} "
        f"fast_path={str(budget.fast_path).lower()}"
    )
