"""M1: the comment-retry queue (03a 4.2(3), 03c C6, chair decision 3).

Every published forecast needs its private comment. The publish wrapper saves the comment text to
``$FORECAST_EXPLANATIONS_DIR/<post_id>.md`` BEFORE the prediction POST, and renames it to
``<post_id>.confirmed`` once the comment POST succeeds. A file still named ``.md`` is a queued
comment: the forecast loop's ``scripts/poll_open_questions.py repair-comments`` re-posts it on the
next poll, after checking the bot's own comments so it never posts twice.

The directory is persisted between runs with ``actions/cache`` (not downloadable from a public
repo), never uploaded as an artifact and never committed: these files hold the forecast and its
reasoning while the question is open.

The file name contract (``<post_id>_<question_id>.md`` / ``.confirmed`` / ``.repaired``, any file's
mtime = when it was saved) is shared with ``.github/scripts/poll_open_questions.py``; keep the two in step.

QA1-11: the queue is keyed per QUESTION, not per post. A group post publishes one comment per
sub-question; keyed by post, sub-question B's save overwrote A's file, and A's confirm then retired B's
unposted text. A file written before this change is ``<post_id>.md``; the repair pass still reads it.
Each saved text ends with a ``<!-- QUESTION_ID=<id> -->`` marker, so the repair pass can tell whose
comment on a group post is already there.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from metaculus_bot.constants import FORECAST_EXPLANATIONS_DIR_ENV

logger = logging.getLogger(__name__)

PENDING_SUFFIX = ".md"
CONFIRMED_SUFFIX = ".confirmed"


def explanations_dir() -> Path | None:
    raw = os.getenv(FORECAST_EXPLANATIONS_DIR_ENV, "").strip()
    return Path(raw) if raw else None


QUESTION_MARKER_PREFIX = "<!-- QUESTION_ID="


def queue_key(post_id: int, question_id: int | None) -> str:
    """The file stem for one question's comment: ``<post>_<question>``, or ``<post>`` without a question id."""
    return f"{post_id}_{question_id}" if question_id is not None else str(post_id)


def question_marker(question_id: int) -> str:
    """The value-free line that ties a posted comment to its question (read back by the repair pass)."""
    return f"{QUESTION_MARKER_PREFIX}{question_id} -->"


def save_pending(
    post_id: int, text: str, directory: Path | None = None, *, question_id: int | None = None
) -> Path | None:
    """Write the comment text before anything is posted. Best-effort: a disk error never blocks a publish."""
    directory = directory if directory is not None else explanations_dir()
    if directory is None:
        return None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{queue_key(post_id, question_id)}{PENDING_SUFFIX}"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return path
    except OSError as exc:
        logger.warning("COMMENT_QUEUE_WRITE_FAILED: post=%s error=%s", post_id, type(exc).__name__)
        return None


def confirm(post_id: int, directory: Path | None = None, *, question_id: int | None = None) -> None:
    """Retire THIS question's queued text; a sibling sub-question's file is never touched."""
    directory = directory if directory is not None else explanations_dir()
    if directory is None:
        return
    path = directory / f"{queue_key(post_id, question_id)}{PENDING_SUFFIX}"
    try:
        if path.exists():
            path.replace(path.with_suffix(CONFIRMED_SUFFIX))
    except OSError as exc:
        logger.warning("COMMENT_QUEUE_CONFIRM_FAILED: post=%s error=%s", post_id, type(exc).__name__)


def pending_post_ids(directory: Path | None = None) -> list[int]:
    directory = directory if directory is not None else explanations_dir()
    if directory is None or not directory.is_dir():
        return []
    return sorted({int(p.stem.split("_", 1)[0]) for p in directory.glob(f"*{PENDING_SUFFIX}") if _is_key(p.stem)})


def _is_key(stem: str) -> bool:
    parts = stem.split("_")
    return 1 <= len(parts) <= 2 and all(part.isdigit() for part in parts)
