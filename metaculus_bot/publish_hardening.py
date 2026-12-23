"""Wall-clock hardening for the synchronous Metaculus publish path.

forecasting-tools makes the publish POSTs against
``https://www.metaculus.com/api/`` via blocking ``requests.post`` calls (see
``forecasting_tools/helpers/metaculus_client.py``). The three prediction POSTs
all funnel through one shared private helper; the comment POST is standalone:

- ``post_binary_question_prediction`` / ``post_numeric_question_prediction`` /
  ``post_multiple_choice_question_prediction`` -> ``_post_question_prediction`` -> ``requests.post``
- ``post_question_comment`` -> ``requests.post``

If the Metaculus API hangs mid-tournament, those calls block the asyncio event
loop (they're invoked synchronously from inside the ``async def
publish_report_to_metaculus`` methods on each report type) and block every other
Q in the batch from publishing. ``apply_publish_hardening()`` monkey-patches the
shared prediction helper ``_post_question_prediction`` (which covers all three
prediction types) and ``post_question_comment`` at startup with two layers of
defense:

1. Request-side socket timeout (primary): for the duration of the wrapped call,
   ``requests.post`` on the metaculus_client module is patched to set
   ``timeout=PUBLISH_POST_TIMEOUT``. This makes the underlying socket actually
   close when the server stalls, so the worker thread terminates instead of
   leaking.

2. ``concurrent.futures.Future.result(timeout=...)`` cap (belt-and-suspenders):
   covers pathological cases where a request might somehow ignore the socket
   timeout (e.g. unbounded DNS resolution before connect). Note that
   ``Future.cancel()`` does NOT interrupt a running thread; without layer (1)
   the worker would keep running until socket close, risking duplicate publishes
   on retry. Because we patch the shared private helper and unwrap its upstream
   ``@retry_with_exponential_backoff`` (below), there is no inner retry left to
   catch the socket-close ``Timeout`` and sleep through it, so an abandoned
   worker dies when its socket closes at ``PUBLISH_POST_TIMEOUT`` rather than
   lingering for minutes. Layer (1) makes the abandoned-worker scenario
   unreachable.

Each wrapper retries once on timeout / connection error. QA7 n3: a forecast POST is retried in-run only when the
first attempt provably sent nothing (connect phase, or a definitive 408/429); after an ambiguous failure it is read
back and, unless it landed, left "unknown" for the poll's duplicate guard (``_reconcile_before_retry``).

**Why patch the private helper, not the public prediction wrappers.** The three
public ``post_*_question_prediction`` methods are *undecorated* wrappers that do
synchronous input validation (bounds/monotonicity checks that raise
``ValueError``) and then delegate to the ``@retry_with_exponential_backoff()``-
decorated ``_post_question_prediction``. Patching the public wrappers (as an
earlier version did) left that inner upstream retry in place — a second retry
loop *beneath* ours. On a stall the outer ``Future.result`` cap fired at 20s but
the abandoned worker kept running for 2-4 min inside the inner retry (catch
socket-close ``Timeout`` -> ``sleep(min(delay*jitter, 75s))`` -> retry), which
(a) widened the window in which overlapping publishes leaked the process-global
patched ``requests.post`` (that per-call save/restore is gone — see
``_install_post_timeout_override``) and
(b) saturated the publish thread pool during a sustained API stall. Patching
``_post_question_prediction`` and unwrapping its decorator collapses the
prediction path to a single retry layer; the public wrappers keep their
validation on the caller thread and delegate into the hardened helper. (The one
non-idempotent publish, ``post_question_comment``, was already single-layer and
stays wrapped exactly as before.)

**0.2.92 architecture.** Publishing moved from the (now deprecated)
``MetaculusApi`` classmethod shim onto ``MetaculusClient``. ``ForecastBot``
publishes through an *instance* — ``report.publish_report_to_metaculus`` calls
``metaculus_client.post_*(...)`` on ``self.metaculus_client = MetaculusClient()``.
Patching the deprecated ``MetaculusApi`` shim would test green and silently
no-op in prod, so we patch ``MetaculusClient`` at the class level (plain instance
methods): instance method lookup resolves through the class, so a class-level
patch covers every instance the bot builds.

Two 0.2.92 behaviors shape the two layers:

- ``MetaculusClient`` now passes ``timeout=self.timeout`` (default 30s) on the
  POST, so a naive ``setdefault`` timeout injection would be a no-op. Layer (1)
  therefore **overrides** the timeout to the tighter ``PUBLISH_POST_TIMEOUT``
  (20s) for the duration of the wrapped call — this aligns the worker-side socket
  close with the caller-side ``Future.result`` cap (both 20s) so the worker
  thread dies at the cap instead of lingering to the upstream 30s. Overriding is
  safe here: the only caller is ``MetaculusClient`` itself (small publish
  payloads), and a tighter publish ceiling is exactly the intent.
- Both patched methods (``_post_question_prediction`` and
  ``post_question_comment``) are ``@retry_with_exponential_backoff()`` decorated
  upstream. We wrap **beneath** that decorator (via ``__wrapped__``) for both, so
  ours is the single retry layer on each path. Total wall-clock is bounded by the
  ``Future.result`` cap regardless, and duplicate-publish risk on retry is
  inherent to any retry-on-timeout (a re-POST is an idempotent overwrite for
  predictions).

We use ``concurrent.futures.ThreadPoolExecutor`` (rather than asyncio.to_thread)
because the patched callsite remains synchronous — calling code is
``metaculus_client.post_*(...)`` without await — so we can't return a coroutine.

The wrappers are attached as plain functions (instance methods) so both
class-level and instance-level calls preserve the original ``self``-first calling
convention (0.2.92 uses instance methods, not classmethods).

**Layer 3: get the whole publish off the event loop
(``apply_report_publish_offload``).** Layers 1 and 2 bound how long a POST can
take; neither stops it from freezing everything else. The caller-side
``future.result(timeout=...)`` is a *synchronous* block, and its only caller is
ft's ``async def publish_report_to_metaculus``, whose body issues both POSTs with
no await and no ``to_thread`` (verified on 0.2.92 for all three report types:
zero ``await`` expressions in those bodies). So the event loop is pinned for the
full publish — measured at 2.01s for a 2s stubbed publish, with an
``asyncio.sleep(0.01)`` heartbeat getting 4 ticks instead of ~200.

That matters because ft's ``forecast_questions`` runs every question of a batch
under one ``asyncio.gather``. While the loop is pinned, no sibling question's
tasks can run, but their wall-clock deadlines keep advancing
(``_forecaster_with_soft_deadline``, ``PER_QUESTION_WALL_CLOCK_DEADLINE``,
``GAP_FILL_V2_WALL_DEADLINE``, ``PREDICTION_MARKET_TIMEOUT``). A forecaster near
its soft deadline is then cancelled on time it never got to use and recorded as
``DROP_CAUSE_TIMEOUT_SOFT_DEADLINE`` — a misattributed drop that degrades the
ensemble, and with ``MIN_FORECASTERS_TO_PUBLISH=1`` can shrink it to one. Real
cost per question is two ``_sleep_between_requests`` calls (``time.sleep``, 3.5-4.5s
each) plus network, and up to ``PUBLISH_POST_TIMEOUT * (PUBLISH_POST_RETRIES+1)``
per POST if Metaculus stalls.

The fix wraps the *async* seam — ``publish_report_to_metaculus`` on each report
class — with ``await asyncio.to_thread(...)``, so both POSTs and the blocking
wait ride a worker thread and the loop stays free. Patching there rather than
inside the sync wrapper is what makes it possible at all: the sync wrapper cannot
return a coroutine (see above), whereas this method already is one.

**Layer 4: the pre-publish close-time gate.** That same async seam is the last
point that still knows WHICH question is being published, so it is where
``publish_gate.skip_publish_if_closed`` runs. A question that closed mid-run
cannot accept a forecast, and POSTing anyway earns a 405 that propagates out of
ft's per-question handler and (via ``cli.main``'s ``log_report_summary``) takes
the end-of-run alertable summary with it — the q45085 shape. See
``metaculus_bot/publish_gate.py`` for why the gate carries no safety margin and
why it skips the comment POST too.

Idempotent: calling ``apply_publish_hardening()`` more than once is a no-op
(checked via a sentinel attribute on ``MetaculusClient``). It applies all four
layers, so there is one entry point for publish hardening.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import logging
import os
import threading
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import requests
from forecasting_tools.data_models.binary_report import BinaryReport
from forecasting_tools.data_models.forecast_report import ForecastReport
from forecasting_tools.data_models.multiple_choice_report import MultipleChoiceReport
from forecasting_tools.data_models.numeric_report import NumericReport
from forecasting_tools.helpers import metaculus_client as _ft_metaculus_client
from forecasting_tools.helpers.metaculus_client import MetaculusClient
from urllib3.exceptions import NewConnectionError

from metaculus_bot.comment_queue import QUESTION_MARKER_PREFIX, confirm, question_marker, save_pending
from metaculus_bot.constants import (
    COMMENT_POST_ATTEMPTS,
    METACULUS_BOT_USER_ID_ENV,
    PUBLISH_POST_RETRIES,
    PUBLISH_POST_TIMEOUT,
    QUESTION_PLATFORM_HOSTS,
    RUN_DEADLINE_EPOCH_ENV,
)
from metaculus_bot.final_validation import final_validation_note, validate_and_repair
from metaculus_bot.http_status import http_status_from_exception
from metaculus_bot.publish_gate import skip_publish_if_closed
from metaculus_bot.question_state import (
    ACCEPTED,
    COMMENT_PENDING,
    COMPLETE,
    REJECTED,
    UNKNOWN,
    QuestionStateError,
)
from metaculus_bot.question_state import record as record_question_state
from metaculus_bot.run_status import RUN_STATUS, PublishKind, safe_error_type_from_exception
from metaculus_bot.time_utils import _as_utc

assert PUBLISH_POST_RETRIES >= 0, "PUBLISH_POST_RETRIES must be non-negative"

logger = logging.getLogger(__name__)

_SENTINEL = "_publish_hardening_applied"

# Layer 3's seam: the async publish entry point each report class defines, and the
# report classes the bot actually publishes through (one per forecastable question
# type, via DataOrganizer.get_report_type_for_question_type — pinned in
# tests/test_publish_hardening_concurrency.py so a new question type can't quietly
# publish unoffloaded). ConditionalReport is excluded deliberately: the bot never
# builds one, and its publish just delegates to the yes/no reports, which are
# BinaryReports already covered here.
_PUBLISH_METHOD = "publish_report_to_metaculus"
_PATCHED_REPORT_TYPES: tuple[type[ForecastReport], ...] = (
    BinaryReport,
    NumericReport,
    MultipleChoiceReport,
)
# Per-function marker, not a class attribute: the report classes inherit from a common
# base, so a class-level sentinel on one would read as set on its siblings and skip
# their patch.
_REPORT_SENTINEL = "_publish_offload_applied"

# Method names to patch. Both are @retry_with_exponential_backoff()-decorated
# instance methods on MetaculusClient that each wrap a single requests.post; we
# install our wrapper *beneath* the upstream decorator (via __wrapped__) so ours
# is the single retry layer. ``_post_question_prediction`` is the shared private
# helper that all three public ``post_*_question_prediction`` wrappers delegate
# to, so patching it hardens every prediction type at once (the public wrappers
# keep their synchronous input validation on the caller thread). We deliberately
# do NOT patch the public prediction wrappers: they're undecorated, so wrapping
# them would leave the inner upstream retry on ``_post_question_prediction`` in
# place, stacking two retry loops on the prediction path (see module docstring).
_PATCHED_METHODS: tuple[str, ...] = (
    "_post_question_prediction",
    "post_question_comment",
)

# Single shared executor across both wrappers. Publish calls are infrequent
# and serialized within a single Q's publish_report_to_metaculus().
_executor: concurrent.futures.ThreadPoolExecutor | None = None

# Per-run count of publish attempts that exhausted the retry budget — the counter
# that makes a publish-ATTEMPT failure visible. ``questions_failed_to_publish``
# increments only under the min-forecasters floor ("too thin to attempt"), so
# before this counter a 405/500/exhausted-timeout out of the actual POST left
# every counter at zero (q45085, 2026-08-03: two failed attempts, counters all
# zero). Module-scoped like ``prediction_market._SOURCE_LOSSES`` because the
# wrapper has no handle back to the bot; ``forecast_questions`` resets it at run
# start. Telemetry only — the exception still propagates exactly as before.
_PUBLISH_ATTEMPT_FAILURES: int = 0

# Layer 3 runs each report's publish on its own worker thread, and ft's
# asyncio.gather can have several questions publishing at once, so two exhausted
# publishes really can reach the increment concurrently. ``+=`` on a module global
# is interruptible between bytecodes, so an unlocked pair could lose one — the
# undercount that would let a two-question publish outage read as one. Same
# reasoning as ``fallback_openrouter.record_donated_key_fallback``'s accounting
# block; the lock is held for one addition and never around I/O.
_COUNTER_LOCK = threading.Lock()

# 4xx statuses worth a second attempt. Every other 4xx is a permanent verdict on
# THIS request — a 405 "already closed to forecasting", a 401 on a bad token, a 400
# malformed payload — so retrying can only burn wall clock inside the per-question
# budget and delay every sibling question's publish. q45085 spent its second
# attempt 4s later on a 405 that could not have succeeded. 5xx and transport-level
# failures (socket timeout, connection reset) still retry exactly as before.
_RETRYABLE_4XX: frozenset[int] = frozenset({408, 429})

# The __cause__ walk + "Status code: NNN" fallback that recovers the status ft's
# message-only HTTPError re-raise hides now lives in metaculus_bot.http_status
# (shared with fetch_hardening, whose retry policy is deliberately different).


def _bump_publish_attempt_failure() -> None:
    global _PUBLISH_ATTEMPT_FAILURES
    with _COUNTER_LOCK:
        _PUBLISH_ATTEMPT_FAILURES += 1


def publish_attempt_failures() -> int:
    """Per-run count of retry-exhausted publish attempts (folded into alertable_count)."""
    return _PUBLISH_ATTEMPT_FAILURES


def reset_publish_attempt_failures() -> None:
    """Zero the counter at run start; without this it leaks across runs/tests sharing a process."""
    global _PUBLISH_ATTEMPT_FAILURES
    _PUBLISH_ATTEMPT_FAILURES = 0


def _is_retryable(exc: BaseException) -> bool:
    """False only for a 4xx that a second identical POST cannot fix.

    Unknown status (a bare connection error, a timeout) means retry: the whole
    point of the retry budget is transport flakiness, and refusing to retry
    something we couldn't classify would be a regression. Deliberately the
    INVERSE default of ``fetch_hardening``'s policy (which allow-lists retryable
    statuses): a lost publish forfeits the question, a lost fetch retries next
    run. The status read is shared (``metaculus_bot.http_status``); only the
    policies differ.
    """
    status = http_status_from_exception(exc)
    if status is None or not 400 <= status < 500:
        return True
    return status in _RETRYABLE_4XX


def _get_executor() -> concurrent.futures.ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="publish-hardening")
    return _executor


def _install_post_timeout_override(timeout_s: float) -> None:
    """Patch ``metaculus_client.requests.post`` ONCE to force ``timeout=timeout_s``.

    Overrides (not setdefault) the timeout: 0.2.92's ``MetaculusClient`` always
    passes ``timeout=self.timeout`` (30s), so a setdefault would never fire. We
    force our tighter publish ceiling so the socket closes in step with the
    caller-side ``Future.result`` cap.

    **Installed once and left in place**, matching ``fetch_hardening``'s GET twin
    (``_install_get_timeout_default``, which chose this shape for the same
    reason). This was previously a per-call context manager that saved and
    restored the module global, which is only correct under strict LIFO nesting —
    and the timeout-and-retry path violates that by construction: ``future.cancel()``
    returns False on a running future, so a timed-out orphan and its retry are
    both alive in the shared pool, both inside the context manager. Reproduced
    with two overlapping entries where the outer exits first: it restores the
    ORIGINAL post, so the inner's wrapper stays installed permanently, one layer
    deeper per occurrence, with no way back. The class-patch sentinel didn't help
    — it guards the one-time method patch, not this per-call one.

    **Scoped to the question-platform hosts** (``QUESTION_PLATFORM_HOSTS``: Metaculus and
    Mantic), which the per-call version got for free and a permanent install does
    not: ``metaculus_client.requests`` IS the global ``requests`` module (verified —
    ``mc.requests is requests``), so an unconditional forced timeout would also
    re-time every OTHER POST in the process. Real POST callers share it:
    ``exa_py.api``, litellm's Databricks path, huggingface_hub, streamlit. A 20s
    publish ceiling is right for a small publish payload and wrong for a long
    research call, and *lowering* someone else's timeout can only manufacture
    failures. So the host check is what makes the install-once shape safe, not
    decoration. Mantic is inside the scope because its publishes go through the
    same client: left unbounded, a stalled Mantic POST would be abandoned by the
    caller-side ``Future.result`` cap while its worker thread ran on, which is the
    duplicate-publish shape layer 1 exists to prevent.

    Idempotent by construction: the only caller is ``apply_publish_hardening``,
    which is itself sentinel-guarded, so no double-wrapping.
    """
    wrapped = _wrap_post_with_timeout(_ft_metaculus_client.requests.post, timeout_s)
    # ParamSpec preserves the runtime signature; ty cannot match module-level monkey-patching.
    _ft_metaculus_client.requests.post = wrapped  # ty: ignore[invalid-assignment]


def _wrap_post_with_timeout[**P](
    original_post: Callable[P, requests.Response], timeout_s: float
) -> Callable[P, requests.Response]:
    @functools.wraps(original_post)
    def post_with_timeout(*args: Any, **kwargs: Any) -> requests.Response:
        # ft normally passes the URL positionally, but preserve its keyword form too.
        url = args[0] if args else kwargs.get("url", "")
        if isinstance(url, bytes):
            url = url.decode("utf-8", errors="replace")
        # Matched on the host substring alone, so a METACULUS_API_BASE_URL override with a
        # different path still hits and every platform the client publishes to is inside the scope.
        if isinstance(url, str) and any(host in url for host in QUESTION_PLATFORM_HOSTS):
            kwargs["timeout"] = timeout_s
        return original_post(*args, **kwargs)

    return post_with_timeout


class ForecastStateUnknownError(RuntimeError):
    """QA5 N-02: a forecast POST failed ambiguously and the bot's own forecast could not be read back."""


# Seconds between read-backs of a possibly-landed forecast (QA5 N-02). QA6 M1: the read-back polls
# FORECAST_RECONCILE_READS times (about 48 s in all), because a slow backend can commit well after the client gave up.
FORECAST_RECONCILE_WAIT_S: float = 8.0
FORECAST_RECONCILE_READS: int = 6
# QA6 M1: after a caller-side timeout the POST is still running on its worker; never send another while it may land.
# Wait this long for it to finish; if it is still running, the state stays unknown and the poll reconciles later.
FORECAST_ORPHAN_WAIT_S: float = 60.0
# QA7 n2: the orphan wait and the read-back end this long before the question's close or RUN_DEADLINE_EPOCH, whichever
# is sooner, so a slow settle never runs past either. The window only shrinks: it never makes a retry possible.
SETTLE_DEADLINE_MARGIN_S: float = 5.0


def _settle_deadline(scope: Any) -> tuple[float, str] | None:
    """QA7 n2: the epoch the settle must end by, and which bound set it (``close`` / ``run_deadline``); None if none."""
    bounds: list[tuple[float, str]] = []
    close = getattr(scope, "close_epoch", None)
    if close is not None:
        bounds.append((close - SETTLE_DEADLINE_MARGIN_S, "close"))
    raw = os.getenv(RUN_DEADLINE_EPOCH_ENV, "").strip()
    if raw:
        with contextlib.suppress(ValueError):  # unparseable: the same as unset, as in time_budget
            bounds.append((float(raw) - SETTLE_DEADLINE_MARGIN_S, "run_deadline"))
    return min(bounds) if bounds else None


def _unknown_at_deadline(post_id: Any, question_id: Any, reason: str) -> None:
    """QA7 n2: the settle ran out of time with the state still unknown. Terminal for this run; the loop alerts."""
    logger.error("FORECAST_STATE_UNKNOWN_AT_DEADLINE: post=%s question=%s reason=%s", post_id, question_id, reason)


def _connect_phase(exc: BaseException) -> bool:
    """QA7 n3: the request never reached the server (no TCP connection was made), so nothing can have been stored.

    Only requests' ConnectTimeout, or a ConnectionError whose cause chain holds urllib3's NewConnectionError (refused,
    unreachable, DNS). A reset or a dropped connection after the request was sent is not connect-phase.
    """
    if isinstance(exc, requests.ConnectTimeout):
        return True
    if not isinstance(exc, requests.ConnectionError):
        return False
    seen: set[int] = set()
    stack: list[Any] = [exc]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, NewConnectionError):
            return True
        if isinstance(cur, BaseException):
            stack.extend([cur.__cause__, cur.__context__, getattr(cur, "reason", None), *cur.args])
    return False


def _ambiguous(exc: BaseException) -> bool:
    """A failure after which the POST may have been stored: a timeout, a transport error or a 5xx answer.

    QA7 n3: a connect-phase failure is not ambiguous: the request never left, so it stored nothing.
    """
    if _connect_phase(exc):
        return False
    status = http_status_from_exception(exc)
    return status is None or status >= 500


def _own_forecast_state(client: Any, post_id: int | None, question_id: int | None) -> bool | None:
    """Did the bot's forecast on ``question_id`` land? True / False, or None when it cannot be read.

    Reads the post with the bot's token: the question's ``my_forecasts`` block (latest or history) is the
    bot's own forecast. Any read failure, a missing block or a question not on the post is None (unknown).
    """
    if post_id is None or question_id is None:
        return None
    try:
        response = requests.get(
            f"{client.base_url}/posts/{post_id}/",
            timeout=PUBLISH_POST_TIMEOUT,
            **client._get_auth_headers(),
        )
        response.raise_for_status()
        data = response.json()
    except Exception:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: unreadable is "unknown", never "absent"
        return None
    questions = [data.get("question")] if isinstance(data.get("question"), dict) else []
    group = data.get("group_of_questions")
    if isinstance(group, dict):
        questions += [q for q in group.get("questions") or [] if isinstance(q, dict)]
    for q in questions:
        if q.get("id") == question_id:
            mine = q.get("my_forecasts")
            if not isinstance(mine, dict):
                return None
            return bool(mine.get("latest")) or bool(mine.get("history"))
    return None


def _note_state(scope: Any, state: str) -> None:
    """Record an outcome after the POST; a failed write leaves the question "unknown" (reconciled by the poll)."""
    if scope is None:
        return
    try:
        record_question_state(scope.question_id, scope.post_id, state)
    except QuestionStateError:
        logger.error("QUESTION_STATE_STALE: post=%s question=%s left unknown", scope.post_id, scope.question_id)


def _write_ahead_unknown(publish_kind: str) -> Any:
    """QA5 N-09: write-ahead. From here until an outcome is known the question is "unknown" (it may land), so a run
    killed mid-POST never looks "not attempted" to the next poll. A failed write raises: no POST goes out."""
    scope = _PUBLISH_SCOPE.get() if publish_kind == "forecasts" else None
    if scope is not None:
        record_question_state(scope.question_id, scope.post_id, UNKNOWN)
    return scope


def _record_terminal_failure(publish_kind: PublishKind, scope: Any, last_exc: BaseException) -> None:
    _bump_publish_attempt_failure()
    if not _ambiguous(last_exc) and not isinstance(last_exc, ForecastStateUnknownError):
        _note_state(scope, REJECTED)  # a 4xx stored nothing; any other failure stays "unknown"
    RUN_STATUS.record_publish_failure(
        publish_kind,
        error_type=safe_error_type_from_exception(last_exc),
        http_status=http_status_from_exception(last_exc),
    )


class _OrphanRejected(Exception):
    """The timed-out POST finished on its worker with a definitive (4xx) answer: it stored nothing."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(repr(cause))
        self.cause = cause


_NOT_SENT: Any = object()  # QA7 n3: the orphan failed in the connect phase, so it sent nothing


def _settle_orphan(orphan: concurrent.futures.Future[Any] | None, wait_s: float | None = None) -> Any:
    """QA6 M1: wait for a timed-out POST's worker before anything else is sent.

    True: it finished with a 2xx (landed). None: still running after the bound. False: it failed ambiguously, or
    there was no orphan (read back next). _NOT_SENT: it failed before connecting. Raises _OrphanRejected on a 4xx.
    """
    if orphan is None:
        return False
    try:
        orphan.result(timeout=FORECAST_ORPHAN_WAIT_S if wait_s is None else max(0.0, wait_s))
    except concurrent.futures.TimeoutError:
        return None
    except Exception as exc:  # HARNESS-SCAN-EXEMPT-broad-except: the orphan's own failure is classified, not raised
        if _connect_phase(exc):
            return _NOT_SENT
        if not _ambiguous(exc):
            raise _OrphanRejected(exc) from exc
        return False
    return True


def _reconcile_before_retry(args: tuple[Any, ...], orphan: concurrent.futures.Future[Any] | None = None) -> bool | None:
    """QA5 N-02 / QA6 M1 / QA7 n3: the last POST may have been stored. Settle it before any further POST.

    First the timed-out worker, if any, is waited for (FORECAST_ORPHAN_WAIT_S): a 2xx there means it landed, and a
    worker still running means unknown. Then the bot's own forecast is read back FORECAST_RECONCILE_READS times,
    FORECAST_RECONCILE_WAIT_S apart. True: it landed (state accepted, nothing more is posted). False: the orphan
    failed in the connect phase, so it sent nothing and one retry may go. None: unknown, nothing more is posted.

    QA7 n3: absence alone never licenses a second POST in-run. A server can commit after every read here has
    said absent, so the question stays "unknown" and the poll reconciles it on every later poll; it re-runs only
    once its history still reads absent VISIBILITY_HOLD_S (N = 20 min, in poll_open_questions.py) after
    the POST (``posted_at``).
    """
    scope = _PUBLISH_SCOPE.get()
    post_id = scope.post_id if scope is not None else None
    question_id = scope.question_id if scope is not None else None
    deadline = _settle_deadline(scope)
    orphan_wait = FORECAST_ORPHAN_WAIT_S
    if deadline is not None:
        orphan_wait = min(orphan_wait, deadline[0] - time.time())
    settled = _settle_orphan(orphan, orphan_wait)
    if settled is None and orphan is not None:
        logger.error(
            "FORECAST_STATE_UNKNOWN: post=%s question=%s; the timed-out POST is still running, not posting again",
            post_id,
            question_id,
        )
        if orphan_wait < FORECAST_ORPHAN_WAIT_S and deadline is not None:
            _unknown_at_deadline(post_id, question_id, deadline[1])
        return None
    if settled is True:
        logger.warning("FORECAST_RECONCILED: post=%s question=%s landed=true via=worker", post_id, question_id)
        _note_state(scope, ACCEPTED)
        return True
    if settled is _NOT_SENT:
        return False
    landed, cut_short = _read_back(args[0] if args else None, post_id, question_id, deadline)
    if landed:
        logger.warning("FORECAST_RECONCILED: post=%s question=%s landed=true", post_id, question_id)
        _note_state(scope, ACCEPTED)
        return True
    # Unreadable or absent: either way unknown (QA7 n3: absence inside the duplicate guard is not proof).
    logger.error("FORECAST_STATE_UNKNOWN: post=%s question=%s; not posting again", post_id, question_id)
    if cut_short and deadline is not None:
        _unknown_at_deadline(post_id, question_id, deadline[1])
    return None


def _read_back(
    client: Any, post_id: int | None, question_id: int | None, deadline: tuple[float, str] | None
) -> tuple[bool, bool]:
    """Poll the bot's own forecast up to FORECAST_RECONCILE_READS times. Returns (landed, cut short by the deadline).

    QA7 n2: a read never starts past the deadline; when less than one wait is left, one last read goes at the
    deadline and the loop stops there.
    """
    for _ in range(max(1, FORECAST_RECONCILE_READS)):
        wait, last = FORECAST_RECONCILE_WAIT_S, False
        if deadline is not None:
            left = deadline[0] - time.time()
            if left <= 0:
                return False, True
            if left < wait:
                wait, last = left, True
        time.sleep(wait)
        if _own_forecast_state(client, post_id, question_id) is True:
            return True, False
        if last:
            return False, True
    return False, False


_RETRY_GO, _RETRY_RETURN, _RETRY_STOP = "go", "return", "stop"


def _settle_before_retry(
    publish_kind: str,
    method_name: str,
    args: tuple[Any, ...],
    *,
    orphan: concurrent.futures.Future[Any] | None,
    last_exc: BaseException,
) -> tuple[str, Any, BaseException]:
    """QA5 N-02 / QA6 M1: what may happen before attempt N > 1: go (send again), return (it landed), stop.

    A forecast after an ambiguous failure is reconciled (worker, then polled read-back). A comment POST whose worker
    timed out is waited for: landed returns its result, still running stops. A definitive 4xx from the orphan stops.
    """
    try:
        if publish_kind == "forecasts":
            if not _ambiguous(last_exc):
                return _RETRY_GO, None, last_exc
            verdict = _reconcile_before_retry(args, orphan)
            if verdict is True:
                return _RETRY_RETURN, None, last_exc
            if verdict is None:
                unknown = ForecastStateUnknownError(f"{method_name}: forecast state unknown after {last_exc!r}")
                return _RETRY_STOP, None, unknown
            return _RETRY_GO, None, last_exc
        if orphan is None:
            return _RETRY_GO, None, last_exc
        settled = _settle_orphan(orphan)
        if settled is True:
            return _RETRY_RETURN, orphan.result(), last_exc
        return (_RETRY_STOP if settled is None else _RETRY_GO), None, last_exc
    except _OrphanRejected as rejected:
        return _RETRY_STOP, None, rejected.cause


def _wrap_with_timeout_retry(method_name: str, original: Callable[..., Any]) -> Callable[..., Any]:
    """Return a sync wrapper that runs ``original`` on a worker thread with timeout + retry.

    ``original`` is the undecorated MetaculusClient instance method, so the
    wrapper is installed as a plain function (an instance method) and forwards
    ``self`` through ``*args`` transparently. The wrapper layers two timeout
    mechanisms:
    - Request-side: ``requests.post`` on metaculus_client is patched once at
      ``apply_publish_hardening`` time to force ``timeout=PUBLISH_POST_TIMEOUT``,
      bounding the underlying socket (see ``_install_post_timeout_override`` for
      why that install is global rather than per-call).
    - Caller-side: ``Future.result(timeout=...)`` provides a final ceiling.
    """

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        publish_kind = "comments" if "comment" in method_name.lower() else "forecasts"
        RUN_STATUS.record_publish_attempt(publish_kind)
        executor = _get_executor()
        # read at call time so tests' monkeypatch is honored; QA1-15: one attempt for a queued comment POST
        attempts = 1 if _SINGLE_ATTEMPT.get() else PUBLISH_POST_RETRIES + 1

        last_exc: BaseException = RuntimeError(f"PUBLISH_HARDENING: {method_name} loop exited without running")
        scope_now = _write_ahead_unknown(publish_kind)
        orphan: concurrent.futures.Future[Any] | None = None
        for attempt in range(1, attempts + 1):
            if attempt > 1:
                action, value, last_exc = _settle_before_retry(
                    publish_kind, method_name, args, orphan=orphan, last_exc=last_exc
                )
                orphan = None
                if action == _RETRY_RETURN:
                    RUN_STATUS.record_publish_success(publish_kind)
                    return value
                if action == _RETRY_STOP:
                    break
            future = executor.submit(original, *args, **kwargs)
            try:
                result = future.result(timeout=PUBLISH_POST_TIMEOUT)
                RUN_STATUS.record_publish_success(publish_kind)
                _note_state(scope_now, ACCEPTED)
                return result
            except concurrent.futures.TimeoutError as exc:
                last_exc = exc
                orphan = future  # QA6 M1: cancel() cannot stop a running POST; it is settled before any retry
                logger.warning(
                    "PUBLISH_HARDENING: %s attempt %d/%d timed out after %ds",
                    method_name,
                    attempt,
                    attempts,
                    PUBLISH_POST_TIMEOUT,
                )
            except requests.RequestException as exc:
                last_exc = exc
                logger.warning(
                    "PUBLISH_HARDENING: %s attempt %d/%d failed (%s: %s)",
                    method_name,
                    attempt,
                    attempts,
                    type(exc).__name__,
                    exc,
                )
                if not _is_retryable(exc):
                    if attempt < attempts:
                        # Deliberately a second line rather than extra text on the one
                        # above: the ``publish_hardening`` MarkerSpec is anchored on the
                        # "attempt N/M failed (Type: msg)" shape, and appending to it
                        # would stop every publish failure from harvesting. This line
                        # carries no "attempt N/M" clause, so the spec ignores it. Only
                        # emitted when a retry was actually forgone — on the last
                        # attempt "not retrying" would be a tautology.
                        logger.warning(
                            "PUBLISH_HARDENING: %s not retrying status %s — a second identical POST cannot succeed",
                            method_name,
                            http_status_from_exception(exc),
                        )
                    break
        # The single terminal failure point on the publish path: every retry burned
        # and the question's POST never landed. Counted here (and only here) so the
        # end-of-run counters see it; the raise is unchanged.
        _record_terminal_failure(publish_kind, scope_now, last_exc)
        raise last_exc

    return wrapper


def _wrap_publish_off_the_loop(original: Callable[..., Any]) -> Callable[..., Any]:
    """Return an async ``publish_report_to_metaculus`` that gates, then runs ``original`` off the loop.

    ``original`` is ft's own coroutine function, whose body issues both POSTs
    synchronously. ``asyncio.to_thread(asyncio.run, coro)`` drives that coroutine to
    completion on a worker thread, so the calling loop keeps servicing every other
    question in ft's ``asyncio.gather`` while the publish blocks.

    A fresh loop per publish is fine here precisely because the body never awaits
    anything: it touches no object bound to the caller's loop, so there is nothing to
    share across the boundary. That is checked by
    ``tests/test_ft_upgrade_seams.py`` — if a future ft version adds a real ``await``
    to these bodies, that pin fails and this wrapper needs revisiting.

    Layer 4 rides here too: this is the last seam that still knows which question is
    being published, so the close-time gate runs before the offload (on the loop
    thread, which is what keeps its counter lock-free). ft's own return value is
    ``None`` for all three report types, so a skip returns ``None`` and is
    indistinguishable to the caller from a completed publish — by design, since ft
    discards it.
    """

    @functools.wraps(original)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        # args[0] is the report instance (these are plain instance methods). Read the
        # question off it with a default because the seam belongs to a third-party
        # class: if a future ft report stops carrying one, the gate must fail OPEN and
        # publish, never silently withhold.
        report = args[0] if args else None
        question = getattr(report, "question", None)
        if skip_publish_if_closed(question):
            return None
        if report is None or question is None or not isinstance(report, _PATCHED_REPORT_TYPES):
            _mark_publish_stage(question, STAGE_POSTING)
            return await asyncio.to_thread(lambda: asyncio.run(original(*args, **kwargs)))
        # QA1-17: the never-skip layer may re-publish a floor only while this publish has not reached a POST.
        _mark_publish_stage(question, STAGE_VALIDATION)
        # tony-bot M1 (03a 4.2(1)): the last check on the aggregated object, on every path.
        repair = validate_and_repair(report)
        if repair.status in ("repaired", "floored", "clipped"):
            # QA1-04: the comment must describe what is POSTED. The explanation was written before the
            # validator ran, so say plainly that the posted forecast is not the one described above.
            report.explanation = f"{report.explanation}\n\n{final_validation_note(repair)}"
        post_id = question.id_of_post
        question_id = question.id_of_question
        if question_id is not None and QUESTION_MARKER_PREFIX not in report.explanation:
            # QA1-11: a value-free marker ties the comment to its question, so the repair pass can tell the
            # sub-questions of a group post apart when it checks whether a queued comment is already posted.
            report.explanation = f"{report.explanation}\n{question_marker(question_id)}"
        if post_id is not None:
            # 03c C6: the comment text is on disk BEFORE the prediction POST, keyed per question (QA1-11).
            # QA5 N-04: fail closed. CommentPersistError propagates here, before any POST: a forecast whose
            # comment could be lost is not sent (the loop's retry ledger tries the question again).
            save_pending(post_id, report.explanation, question_id=question_id)
        close = getattr(question, "close_time", None)
        scope = PublishScope(
            post_id=post_id,
            question_id=question_id,
            close_epoch=_as_utc(close).timestamp() if isinstance(close, datetime) else None,
        )

        def run_in_scope() -> Any:
            token = _PUBLISH_SCOPE.set(scope)
            try:
                return asyncio.run(original(*args, **kwargs))
            finally:
                _PUBLISH_SCOPE.reset(token)

        # From here a prediction POST may land: the never-skip layer never publishes this question again.
        _mark_publish_stage(question, STAGE_POSTING)
        result = await asyncio.to_thread(run_in_scope)
        _finish_publish(question, scope)
        return result

    return wrapper


# --- QA1-17: how far each question's publish got -------------------------------------------------------
#
# The forecaster's never-skip layer after aggregation re-publishes a floor forecast when something fails
# between the members returning and the publish. It must never post twice, so it asks here first: once a
# question's publish has reached STAGE_POSTING, a prediction POST may have landed and the layer re-raises
# instead. Keyed by (post id, question id) so the sub-questions of a group post are tracked apart.
# Written only on the event-loop thread (before the offload), so no lock is needed.

STAGE_VALIDATION = "validation"
STAGE_POSTING = "posting"

_PUBLISH_STAGES: dict[tuple[int | None, int | None], str] = {}


def _stage_key(question: Any) -> tuple[int | None, int | None]:
    return (getattr(question, "id_of_post", None), getattr(question, "id_of_question", None))


def _mark_publish_stage(question: Any, stage: str) -> None:
    if question is not None:
        _PUBLISH_STAGES[_stage_key(question)] = stage


def publish_stage(question: Any) -> str | None:
    """None before the publish seam ran; STAGE_VALIDATION inside it; STAGE_POSTING once a POST may land."""
    return _PUBLISH_STAGES.get(_stage_key(question))


def forget_publish_stage(question: Any) -> None:
    _PUBLISH_STAGES.pop(_stage_key(question), None)


def reset_publish_stages() -> None:
    _PUBLISH_STAGES.clear()


# --- tony-bot M1: comment-retry queue (03a 4.2(3), 03c C6, chair decision 3) ------------------------
#
# ft's report bodies POST the prediction, then the comment, in one method; a comment failure after a
# landed prediction used to leave the forecast uncommented forever (the skip guard never revisits a
# forecast post). Inside a publish (the scope below, set by the offload wrapper on the worker thread),
# the hardened ``post_question_comment`` is retried COMMENT_POST_ATTEMPTS times and, if it still fails,
# reports "queued" instead of raising: the forecast stands, the saved ``<post_id>.md`` stays in the
# queue, and the loop's ``repair-comments`` pass re-posts it. Outside a publish the method behaves as
# before. Log lines name the post and status only, never the forecast or the comment text.


@dataclass
class PublishScope:
    post_id: int | None
    question_id: int | None = None
    close_epoch: float | None = None  # QA7 n2: bounds the settle after an ambiguous forecast failure
    comment_attempted: bool = False
    comment_ok: bool = False


_PUBLISH_SCOPE: ContextVar[PublishScope | None] = ContextVar("_PUBLISH_SCOPE", default=None)
# QA1-15: set while a queued comment POST runs, so the timeout/retry layer sends it once.
_SINGLE_ATTEMPT: ContextVar[bool] = ContextVar("_SINGLE_ATTEMPT", default=False)

_COMMENTS_QUEUED: int = 0


def comments_queued() -> int:
    """Per-run count of forecasts whose comment POST failed every attempt (alertable)."""
    return _COMMENTS_QUEUED


def reset_comments_queued() -> None:
    global _COMMENTS_QUEUED
    _COMMENTS_QUEUED = 0


def _bump_comments_queued() -> None:
    global _COMMENTS_QUEUED
    with _COUNTER_LOCK:
        _COMMENTS_QUEUED += 1


def _finish_publish(question: Any, scope: PublishScope) -> None:
    if scope.comment_attempted and not scope.comment_ok:
        _bump_comments_queued()
        _note_state(scope, COMMENT_PENDING)
    elif scope.comment_ok and scope.post_id is not None:
        confirm(scope.post_id, question_id=scope.question_id)
        _note_state(scope, COMPLETE)
    logger.info(
        "PUBLISH_STATUS: post=%s question=%s forecast=ok comment=%s",
        scope.post_id,
        getattr(question, "id_of_question", None),
        "ok" if scope.comment_ok else ("queued" if scope.comment_attempted else "none"),
    )


def _comment_text_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    if "comment_text" in kwargs:
        return str(kwargs["comment_text"])
    return str(args[2]) if len(args) > 2 else ""


def _own_comment_present(client: Any, post_id: int | None, question_id: int | None, text: str) -> bool | None:
    """QA1-15 / QA5 N-17: is this question's comment already on the post? True / False, or None when unknown.

    Reads the bot's own comments on the post (author = the bot's id from /users/me). It counts when it carries
    this question's marker or is this exact text. Unknown (no bot id, a failed read, a listing with more pages)
    is never "absent": the caller then sends nothing more and leaves the comment to the repair queue.
    """
    raw_id = os.environ.get(METACULUS_BOT_USER_ID_ENV, "").strip()
    if post_id is None or not raw_id.isdigit() or client is None:
        return None
    try:
        response = requests.get(
            f"{client.base_url}/comments/",
            params={"author": int(raw_id), "post": post_id, "is_private": "true", "limit": 100},
            timeout=PUBLISH_POST_TIMEOUT,
            **client._get_auth_headers(),
        )
        response.raise_for_status()
        data = response.json()
    except Exception:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: unreadable is "unknown", never "absent"
        return None
    rows = [c for c in data.get("results") or [] if isinstance(c, dict) and c.get("on_post") == post_id]
    marker = question_marker(question_id) if question_id is not None else None
    wanted = " ".join(text.split())
    for c in rows:
        body = str(c.get("text") or "")
        if (marker is not None and marker in body) or " ".join(body.split()) == wanted:
            return True
    if data.get("next"):
        return None  # more pages than one read covers: unknown, not absent
    return False


def _wrap_comment_with_queue(hardened: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(hardened)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        scope = _PUBLISH_SCOPE.get()
        if scope is None:
            return hardened(*args, **kwargs)
        scope.comment_attempted = True
        # QA1-15: a comment POST is not idempotent. A timeout or a 5xx may still have stored it, so the run sends it
        # ONCE (the timeout layer's own retry is off here) and leaves any retry to the loop's repair pass, which reads
        # the bot's comments first and sends it at most once more: never more than two copies. Only a 429, which
        # stores nothing, is retried in-run.
        token = _SINGLE_ATTEMPT.set(True)
        try:
            for attempt in range(1, COMMENT_POST_ATTEMPTS + 1):
                try:
                    result = hardened(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a lost comment is queued, not raised
                    logger.warning(
                        "COMMENT_POST_FAILED: post=%s attempt=%d/%d error=%s",
                        scope.post_id,
                        attempt,
                        COMMENT_POST_ATTEMPTS,
                        type(exc).__name__,
                    )
                    if http_status_from_exception(exc) != 429 or attempt >= COMMENT_POST_ATTEMPTS:
                        break
                    # QA5 N-17: check before any retry that the comment is not already there.
                    present = _own_comment_present(
                        args[0] if args else None, scope.post_id, scope.question_id, _comment_text_arg(args, kwargs)
                    )
                    if present is None:
                        logger.warning("COMMENT_STATE_UNKNOWN: post=%s; left to the repair queue", scope.post_id)
                        break
                    if present:
                        logger.warning("COMMENT_ALREADY_PRESENT: post=%s; not posting again", scope.post_id)
                        scope.comment_ok = True
                        return None
                    continue
                scope.comment_ok = True
                return result
        finally:
            _SINGLE_ATTEMPT.reset(token)
        return None

    # Re-application must unwrap to ft's undecorated original, exactly as it does for the timeout layer.
    # Pointing ``__wrapped__`` at the timeout wrapper instead nests two executor layers on a re-apply,
    # and five concurrent publishes then deadlock the 4-worker pool until every comment times out.
    wrapper.__wrapped__ = getattr(hardened, "__wrapped__", hardened)  # type: ignore[attr-defined]
    return wrapper


def apply_report_publish_offload() -> None:
    """Move each report type's async publish onto a worker thread. Idempotent.

    Layer 3 (see module docstring): the timeout/retry layers bound how LONG a publish
    takes; this one stops it from freezing every sibling question while it runs.
    """
    for report_type in _PATCHED_REPORT_TYPES:
        raw = report_type.__dict__.get(_PUBLISH_METHOD)
        if raw is None:
            raise AttributeError(
                f"PUBLISH_HARDENING: {report_type.__name__} defines no {_PUBLISH_METHOD!r} to patch. "
                "The forecasting-tools publish seam moved or was renamed; repoint "
                "_PATCHED_REPORT_TYPES (see tests/test_ft_upgrade_seams.py)."
            )
        if getattr(raw, _REPORT_SENTINEL, False):
            continue
        wrapped = _wrap_publish_off_the_loop(raw)
        setattr(wrapped, _REPORT_SENTINEL, True)
        setattr(report_type, _PUBLISH_METHOD, wrapped)


def apply_publish_hardening() -> None:
    """Patch the publish path: forced socket timeout, timeout + retry, and loop offload. Idempotent."""
    if getattr(MetaculusClient, _SENTINEL, False):
        return

    # Layer 1: force the tighter publish timeout on metaculus_client's requests.post.
    # Installed once here rather than per-call — see _install_post_timeout_override.
    _install_post_timeout_override(PUBLISH_POST_TIMEOUT)

    # Layer 3: get the (synchronous-bodied) async publish off the event loop, so a
    # publish can't starve the sibling questions sharing ft's asyncio.gather.
    apply_report_publish_offload()

    for method_name in _PATCHED_METHODS:
        # These are plain instance methods on MetaculusClient (not classmethods),
        # so we install a plain function that Python binds as an instance method.
        # Wrap the *undecorated* original (``__wrapped__``) so we sit beneath the
        # upstream @retry_with_exponential_backoff on both patched methods rather
        # than stacking two retry loops. Fail fast (rather than silently skip) if
        # the seam moved: an ft rename would otherwise leave publishes unhardened.
        raw = MetaculusClient.__dict__.get(method_name)
        if raw is None:
            raise AttributeError(
                f"PUBLISH_HARDENING: MetaculusClient defines no {method_name!r} to patch. "
                "The forecasting-tools publish seam moved or was renamed; repoint "
                "_PATCHED_METHODS (see tests/test_ft_upgrade_seams.py::TestPublishHardeningWrapsRealPublishPath)."
            )
        original_func = getattr(raw, "__wrapped__", raw)
        wrapped = _wrap_with_timeout_retry(method_name, original_func)
        if method_name == "post_question_comment":
            wrapped = _wrap_comment_with_queue(wrapped)
        setattr(MetaculusClient, method_name, wrapped)

    setattr(MetaculusClient, _SENTINEL, True)
    logger.info(
        "Publish hardening applied: %d MetaculusClient.post_* methods wrapped with %ds timeout + %d retry",
        len(_PATCHED_METHODS),
        PUBLISH_POST_TIMEOUT,
        PUBLISH_POST_RETRIES,
    )
