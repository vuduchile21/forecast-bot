"""QA5 N-09: explicit per-question publication states, written by the publish path and read by the loop's poll.

States: ``not_attempted`` (no entry), ``rejected`` (the server refused the forecast: nothing stored, safe to try
again), ``unknown`` (a forecast POST went out and its outcome is not known: it may have landed), ``accepted`` (the
forecast POST succeeded or was read back), ``comment_pending`` (forecast accepted, its comment queued for repair),
``complete`` (forecast and comment both confirmed).

``unknown`` is written BEFORE the forecast POST (write-ahead), so a run killed mid-POST leaves the question
``unknown``, never ``not_attempted``. If that write fails the POST does not go out (``QuestionStateError``).

The file is ``$FORECAST_QUESTION_STATE_PATH`` (JSON), persisted in the encrypted cache. Its format is shared with
``.github/scripts/poll_open_questions.py`` (``load_states`` / ``save_states`` there); keep the two in step.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

from metaculus_bot.constants import FORECAST_QUESTION_STATE_PATH_ENV

logger = logging.getLogger(__name__)

NOT_ATTEMPTED = "not_attempted"
REJECTED = "rejected"
UNKNOWN = "unknown"
ACCEPTED = "accepted"
COMMENT_PENDING = "comment_pending"
COMPLETE = "complete"
STATES = (NOT_ATTEMPTED, REJECTED, UNKNOWN, ACCEPTED, COMMENT_PENDING, COMPLETE)

_LOCK = threading.Lock()


class QuestionStateError(OSError):
    """The write-ahead state could not be saved, so the forecast POST must not go out."""


def state_path() -> Path | None:
    raw = os.getenv(FORECAST_QUESTION_STATE_PATH_ENV, "").strip()
    return Path(raw) if raw else None


def _load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "questions": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("questions"), dict):
        raise ValueError("question state file is not a state map")
    return data


def read_state(question_id: int) -> str:
    path = state_path()
    if path is None:
        return NOT_ATTEMPTED
    with _LOCK:
        entry = _load(path)["questions"].get(str(question_id)) or {}
    return str(entry.get("state") or NOT_ATTEMPTED)


def record(question_id: int | None, post_id: int | None, state: str) -> None:
    """Set one question's state (atomic replace). Raises QuestionStateError when a configured file can't be written.

    No-op when no state path is configured (local runs) or the question id is unknown.
    """
    if state not in STATES:
        raise ValueError(f"unknown question state {state!r}")
    path = state_path()
    if path is None or question_id is None:
        return
    with _LOCK:
        try:
            data = _load(path)
            entry = data["questions"].setdefault(str(question_id), {})
            now = time.time()
            entry.update({"post": post_id, "state": state, "updated": now})
            if state == UNKNOWN:
                # QA7 n3: when the latest possibly-landed forecast POST went out. The poll's duplicate guard counts
                # from here, never from a later write, so no re-run goes out on absence alone within N minutes.
                entry["posted_at"] = now
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
        except (OSError, ValueError) as exc:
            logger.error(
                "QUESTION_STATE_WRITE_FAILED: question=%s state=%s error=%s", question_id, state, type(exc).__name__
            )
            raise QuestionStateError(f"question {question_id}: state {state} not saved ({type(exc).__name__})") from exc
    logger.info("QUESTION_STATE: question=%s post=%s state=%s", question_id, post_id, state)


def record_reached(question_id: int | None, post_id: int | None) -> None:
    """QA6 M2: the bot reached this question (its pipeline started), so this run counts as one attempt on it.

    The loop counts attempts from here, not at launch: a run that crashes at startup never reaches a question and
    never moves it toward safe mode or abandonment. The poll expires counts older than its window. Best effort: a
    failed write is logged, never raised (the write-ahead before any POST still fails closed).
    """
    path = state_path()
    if path is None or question_id is None:
        return
    with _LOCK:
        try:
            data = _load(path)
            entry = data["questions"].setdefault(str(question_id), {})
            entry["attempts"] = int(entry.get("attempts", 0)) + 1
            entry["attempted_at"] = time.time()
            entry.setdefault("post", post_id)
            entry.setdefault("state", NOT_ATTEMPTED)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
        except (OSError, ValueError) as exc:
            logger.error("QUESTION_ATTEMPT_WRITE_FAILED: question=%s error=%s", question_id, type(exc).__name__)
