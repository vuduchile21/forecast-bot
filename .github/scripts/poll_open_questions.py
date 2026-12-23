#!/usr/bin/env python3
"""Cheap poll for the forecast-loop workflow. Stdlib only, so it runs before (and without) ``uv sync``.

Lives at ``scripts/poll_open_questions.py`` in the fork. Three subcommands:

``poll``            List each tournament's OPEN posts with ``with_cp=true`` under the bot's token and
                    classify every question by the token's own ``my_forecasts`` block, exactly as
                    nostream's ``bot_forecast_state`` does (present / absent / unknown; unknown is
                    never forecast, mirroring the fail-shut skip guard). Writes a JSON plan:
                    per mode, which posts to run normally, which in safe mode (after repeated
                    failed attempts), which are abandoned, and which are about to close unforecast.
``mark-attempted``  Increment the per-post attempt ledger after the loop launched a bot run on them.
``repair-comments`` For questions the bot HAS forecast, post any explanation the publish wrapper
                    saved to ``<dir>/<post_id>_<question_id>.md`` (or a legacy ``<post_id>.md``) but
                    could not confirm as posted (comment POST failed after the prediction POST
                    succeeded). Checks the bot's own comments first so a comment is never posted
                    twice; on a group post it matches the comment to its sub-question (QA1-11).

Read-only except ``repair-comments`` (one comment POST per missing comment) and the local ledger.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

API_BASE = os.environ.get("METACULUS_API_BASE", "https://www.metaculus.com/api")
PAGE_SIZE = 100
MAX_PAGES = 5
REQUEST_SPACING_S = 1.0
HTTP_TIMEOUT_S = 30
RETRIES = 3

FORECAST_PRESENT, FORECAST_ABSENT, FORECAST_UNKNOWN = "present", "absent", "unknown"
SAFE_MODE_AFTER_ATTEMPTS = 2  # attempts 1-2 normal; 3-4 safe mode
ABANDON_AFTER_ATTEMPTS = 4  # after 4 failed attempts, stop spending and alert
# QA6 M2: a question's attempt count expires this long after its last attempt, so a burst of failures (an outage, a
# bug fixed since) re-arms the question instead of abandoning it for the season.
ATTEMPT_WINDOW_S = 6 * 3600
CLOSING_ALERT_S = 30 * 60
# An "unknown" younger than this is held even when its own history reads absent. QA7 n3: this is the duplicate guard
# N (>= 10 min by design; 20 min): no forecast is re-posted on the strength of absence alone within N minutes of the
# possibly-landed POST (``posted_at``, written by the bot's write-ahead). The publish path never retries on absence in
# its own run (its read window is far shorter than N), and every poll until close reconciles the unknown again.
VISIBILITY_HOLD_S = 20 * 60


def _constant_from_constants_py(name: str) -> int:
    """An int constant read from ``metaculus_bot/constants.py`` without importing the package (stdlib only).

    Fails SHUT: a missing file or name raises at import, so the poll exits non-zero rather than guessing.
    """
    path = Path(__file__).resolve().parents[2] / "metaculus_bot" / "constants.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.AnnAssign):
            target, expr = node.target, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, expr = node.targets[0], node.value
        else:
            continue
        if isinstance(target, ast.Name) and target.id == name and expr is not None:
            value = ast.literal_eval(expr)
            if isinstance(value, int) and value > 0:
                return value
    raise RuntimeError(f"{name} not found as a positive int literal in {path}")


# QA1-14 / final-QA fix 2: at most this many posts per bot run, soonest-closing first, and that many is the
# research semaphore's width (DEFAULT_MAX_CONCURRENT_RESEARCH, derived, never restated): a batch of 12 behind 6
# slots left the back half waiting while its research window ran down, so it lost the gap-fill loop.
RUN_BATCH_SIZE = _constant_from_constants_py("DEFAULT_MAX_CONCURRENT_RESEARCH")


# ---------------------------------------------------------------------------
# pure functions (unit-tested)
# ---------------------------------------------------------------------------


def bot_forecast_state(question: Mapping[str, Any]) -> str:
    """Mirror of nostream ``scripts.supply_probe_platforms.bot_forecast_state``; keep the two in step."""
    if "my_forecasts" not in question:
        return FORECAST_UNKNOWN
    my_forecasts = question.get("my_forecasts")
    if not isinstance(my_forecasts, Mapping):
        return FORECAST_UNKNOWN
    if my_forecasts.get("history") or my_forecasts.get("latest"):
        return FORECAST_PRESENT
    return FORECAST_ABSENT


def questions_on_post(post: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    group = post.get("group_of_questions")
    if group is not None:
        return list(group.get("questions") or [])
    question = post.get("question")
    return [question] if isinstance(question, Mapping) else []


def _parse_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def post_state(post: Mapping[str, Any]) -> str:
    """A post is ABSENT if any of its questions is absent, UNKNOWN if any is unknown and none absent."""
    states = [bot_forecast_state(q) for q in questions_on_post(post)]
    if not states:
        return FORECAST_UNKNOWN
    if FORECAST_ABSENT in states:
        return FORECAST_ABSENT
    if FORECAST_UNKNOWN in states:
        return FORECAST_UNKNOWN
    return FORECAST_PRESENT


def post_close_time(post: Mapping[str, Any], now: datetime | None = None) -> datetime | None:
    """The close that bounds this post's next run.

    QA5 N-06: with ``now``, only sub-questions still open and not yet forecast count, so a group with one closed
    (or already forecast) sub and one open sub is ranked by the open one instead of looking closed.
    """
    subs = questions_on_post(post)
    if now is not None:
        eligible = [
            t
            for q in subs
            if (t := _parse_ts(q.get("scheduled_close_time"))) is not None
            and t > now
            and bot_forecast_state(q) != FORECAST_PRESENT
        ]
        if eligible:
            return min(eligible)
    times = [t for q in subs if (t := _parse_ts(q.get("scheduled_close_time"))) is not None]
    if times:
        return min(times)
    return _parse_ts(post.get("scheduled_close_time"))


def parse_queue_name(name: str) -> tuple[int, int | None] | None:
    """``<post>_<question>.<suffix>`` or the legacy ``<post>.<suffix>`` -> (post, question or None)."""
    parts = name.split(".", 1)[0].split("_")
    if not 1 <= len(parts) <= 2 or not all(p.isdigit() for p in parts):
        return None
    return int(parts[0]), (int(parts[1]) if len(parts) == 2 else None)


def is_group_post(post: Mapping[str, Any]) -> bool:
    return post.get("group_of_questions") is not None


def _record_comment_targets(post: Mapping[str, Any], pid: int, plan: dict[str, Any]) -> None:
    """QA1-11: group posts, and per sub-question presence so a part-forecast group post's comment is repaired."""
    if is_group_post(post):
        plan["group_posts"].append(pid)
    for q in questions_on_post(post):
        if q.get("id") is not None and bot_forecast_state(q) == FORECAST_PRESENT:
            plan["forecast_present_questions"].append(f"{pid}_{int(q['id'])}")


# QA5 N-09: the publish path's per-question states (metaculus_bot/question_state.py; keep the names in step).
ST_NOT_ATTEMPTED, ST_REJECTED, ST_UNKNOWN = "not_attempted", "rejected", "unknown"
ST_ACCEPTED, ST_COMMENT_PENDING, ST_COMPLETE = "accepted", "comment_pending", "complete"
LANDED_STATES = frozenset({ST_ACCEPTED, ST_COMMENT_PENDING, ST_COMPLETE})
RUNNABLE_STATES = frozenset({ST_NOT_ATTEMPTED, ST_REJECTED})


def load_states(path: Path | None) -> dict[str, dict[str, Any]]:
    """question id -> {post, state, updated, ...}. A missing file is empty; an unreadable one raises (fail shut)."""
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not isinstance(data.get("questions"), dict):
        raise ValueError(f"{path} is not a question state map")
    return {str(k): dict(v) for k, v in data["questions"].items() if isinstance(v, dict)}


def save_states(path: Path, states: Mapping[str, Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "questions": states}, indent=1, sort_keys=True))
    tmp.replace(path)


Reconcile = Callable[[int], Mapping[str, Any]]


def _own_history_state(post: Mapping[str, Any], qid: int) -> str:
    for q in questions_on_post(post):
        if q.get("id") == qid:
            return bot_forecast_state(q)
    return FORECAST_UNKNOWN


def question_runnable(
    question: Mapping[str, Any],
    pid: int,
    states: dict[str, dict[str, Any]],
    now_epoch: float,
    reconcile: Reconcile | None,
    updates: dict[str, dict[str, Any]],
) -> str:
    """One question's verdict: ``present`` / ``runnable`` / ``hold`` / ``unknown`` (alert). Never reads the close.

    The listing's ``my_forecasts`` says present -> present. Listing unreadable -> unknown. Listing absent: a local
    ``not_attempted`` / ``rejected`` is runnable; a local ``accepted`` (or later) is held (the forecast landed and
    the listing lags); a local ``unknown`` is reconciled against the bot's own forecast history on a fresh read of
    the post: landed -> accepted; absent AND the unknown is older than the hold window -> rejected (runnable); a
    younger unknown, or a read that fails, holds. No unknown ever becomes runnable on any other path.
    """
    api = bot_forecast_state(question)
    if api == FORECAST_PRESENT:
        return "present"
    if api == FORECAST_UNKNOWN or question.get("id") is None:
        return "unknown"
    qid = int(question["id"])
    entry = states.get(str(qid)) or {}
    local = str(entry.get("state") or ST_NOT_ATTEMPTED)
    if local in RUNNABLE_STATES:
        return "runnable"
    if local in LANDED_STATES:
        return "hold"
    # local unknown (or a state this script does not know): reconcile, never run blind
    if reconcile is None:
        return "hold"
    try:
        fresh = _own_history_state(reconcile(pid), qid)
    except Exception as exc:  # noqa: BLE001 - unreadable history keeps it unknown
        print(f"QUESTION_STATE_RECONCILE_FAILED: post={pid} question={qid} error={type(exc).__name__}", file=sys.stderr)
        return "unknown"
    if fresh == FORECAST_PRESENT:
        updates[str(qid)] = {**entry, "post": pid, "state": ST_ACCEPTED, "updated": now_epoch}
        return "present"
    age = now_epoch - float(entry.get("posted_at") or entry.get("updated") or now_epoch)
    if fresh == FORECAST_ABSENT and age > VISIBILITY_HOLD_S:
        updates[str(qid)] = {**entry, "post": pid, "state": ST_REJECTED, "updated": now_epoch, "reconciled": True}
        return "runnable"
    return "unknown" if fresh == FORECAST_UNKNOWN else "hold"


def _attempts(ledger: Mapping[str, int], st: Mapping[str, Mapping[str, Any]], pid: int, qids: Sequence[int]) -> int:
    """QA5 N-18: attempts are counted per QUESTION in the cached state file, so they survive the job boundary; the
    legacy per-post ledger (tests, a hand run) still counts, whichever is higher. QA6 M2: the bot writes the count
    when it reaches the question, so a run that crashed at startup adds nothing; expired counts are re-armed first."""
    per_question = [int((st.get(str(q)) or {}).get("attempts", 0)) for q in qids]
    return max([int(ledger.get(str(pid), 0)), *per_question])


def _rearm_expired(
    st: dict[str, dict[str, Any]], updates: dict[str, dict[str, Any]], qids: Sequence[int], now: float
) -> None:
    """QA6 M2: a count whose last attempt is older than ATTEMPT_WINDOW_S is reset, and an abandoned mark cleared."""
    for q in qids:
        entry = st.get(str(q)) or {}
        if int(entry.get("attempts", 0)) <= 0:
            continue
        last = float(entry.get("attempted_at") or entry.get("updated") or 0.0)
        if now - last > ATTEMPT_WINDOW_S:
            fresh = {k: v for k, v in entry.items() if k != "terminal"}
            fresh.update({"attempts": 0, "rearmed_at": now})
            st[str(q)] = updates[str(q)] = fresh


def _mark_terminal(
    st: Mapping[str, Mapping[str, Any]], updates: dict[str, dict[str, Any]], pid: int, qids: Sequence[int], now: float
) -> None:
    for q in qids:
        entry = dict(st.get(str(q)) or {})
        if entry.get("terminal") != "abandoned":
            updates[str(q)] = {**entry, "post": pid, "terminal": "abandoned", "updated": now}


def _bucket(verdicts: Sequence[str], attempts: int) -> str:
    """A post's plan list from its questions' verdicts. QA1-08 residual: one unknown sub holds the whole post.

    QA5 N-09: the close time is not an input, so it can never make a held or unknown question runnable.
    """
    if not verdicts or "unknown" in verdicts:
        return "unknown"
    if "hold" in verdicts:
        return "awaiting_visibility"  # a sibling may have landed: reconcile it before running the post
    if "runnable" not in verdicts:
        return "forecast_present"
    if attempts >= ABANDON_AFTER_ATTEMPTS:
        return "abandoned"
    if attempts >= SAFE_MODE_AFTER_ATTEMPTS:
        return "safe_mode"
    return "normal"


def plan_mode(
    posts: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, int],
    now: datetime,
    states: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    reconcile: Reconcile | None = None,
) -> dict[str, Any]:
    """Split a mode's open posts into run lists. Pure apart from ``reconcile`` (a fresh GET of one post).

    QA5 N-09: the hold is decided per question from its explicit state (``question_runnable``), never from a file's
    mtime and never from the close time: a post closing soon with an unknown sub-question is held and alerted.
    ``state_updates`` lists the states the reconcile settled, for the caller to save.
    """
    st: dict[str, dict[str, Any]] = {k: dict(v) for k, v in (states or {}).items()}
    now_epoch = now.timestamp()
    updates: dict[str, dict[str, Any]] = {}
    closes: dict[int, datetime | None] = {}
    plan: dict[str, Any] = {
        "awaiting_visibility": [],
        "normal": [],
        "safe_mode": [],
        "abandoned": [],
        "abandoned_questions": [],
        "unknown": [],
        "forecast_present": [],
        "closing_soon_unforecast": [],
        "closing_soon_held": [],
        "unknown_alert": [],
        "group_posts": [],
        "forecast_present_questions": [],
    }
    post_questions: dict[str, list[int]] = {}
    for post in posts:
        pid = int(post["id"])
        verdicts = [question_runnable(q, pid, st, now_epoch, reconcile, updates) for q in questions_on_post(post)]
        for qid, upd in updates.items():
            st[qid] = upd
        _record_comment_targets(post, pid, plan)
        close = post_close_time(post, now)
        closes[pid] = close
        if close is not None and close <= now:
            continue  # closed between list and read; nothing to do
        runnable_qids = [
            int(q["id"]) for q, v in zip(questions_on_post(post), verdicts, strict=True) if v == "runnable"
        ]
        _rearm_expired(st, updates, runnable_qids, now_epoch)
        bucket = _bucket(verdicts, _attempts(ledger, st, pid, runnable_qids))
        if bucket == "abandoned":
            _mark_terminal(st, updates, pid, runnable_qids, now_epoch)
            plan["abandoned_questions"].extend(runnable_qids)
        if runnable_qids:
            post_questions[str(pid)] = runnable_qids
        if bucket == "unknown":
            plan["unknown_alert"].append(pid)  # QA1-08: never forecast (fail-shut), but never silent either
        soon = close is not None and (close - now).total_seconds() <= CLOSING_ALERT_S
        if soon and bucket != "unknown" and "runnable" in verdicts:
            plan["closing_soon_unforecast"].append(pid)
        if soon and bucket == "awaiting_visibility":
            plan["closing_soon_held"].append(pid)  # QA6 m1: held (possibly landed) and closing: never silent
        plan[bucket].append(pid)
    for key in plan:
        plan[key].sort()
    plan.update(next_batch(plan["normal"], plan["safe_mode"], closes))
    plan["state_updates"] = updates
    plan["post_questions"] = post_questions
    return plan


def close_order(pids: Sequence[int], closes: Mapping[int, datetime | None]) -> list[int]:
    """Soonest close first; a post with no close time last; ties by post id (stable across polls)."""
    far = datetime.max.replace(tzinfo=UTC)

    def key(pid: int) -> tuple[bool, datetime, int]:
        close = closes.get(pid)
        return (close is None, close if close is not None else far, pid)

    return sorted(pids, key=key)


def next_batch(
    normal: Sequence[int], safe: Sequence[int], closes: Mapping[int, datetime | None], size: int = RUN_BATCH_SIZE
) -> dict[str, Any]:
    """QA1-14: the one bot run to launch now, so the post closing soonest is always forecast first.

    Walks every runnable post (normal and safe mode together) in close order and takes the longest
    prefix that shares the most urgent post's mode, up to ``size``. Everything else waits for the next
    poll, which re-orders from scratch, so a newly listed post that closes sooner jumps the queue. Only
    the batch is marked attempted, so a post cut by the cap never burns a retry it did not get.
    """
    safe_set = set(safe)
    order = close_order([*normal, *safe], closes)
    batch: list[int] = []
    for pid in order:
        if len(batch) >= size or (batch and (pid in safe_set) != (batch[0] in safe_set)):
            break
        batch.append(pid)
    first_close = closes.get(batch[0]) if batch else None
    return {
        "run_order": order,
        "next_batch": batch,
        # QA5 N-08: the batch's most urgent close (UTC ISO), so the loop can order batches ACROSS modes
        "next_close": first_close.astimezone(UTC).isoformat() if first_close is not None else None,
        "next_batch_safe": 1 if batch and batch[0] in safe_set else 0,
        "deferred_to_next_poll": [pid for pid in order if pid not in set(batch)],
    }


def questions_without_comment(
    present_questions: set[str],
    present_posts: Sequence[int],
    own: Mapping[int, Sequence[str]],
    saved: set[QueueKey],
    groups: set[int],
) -> list[QueueKey]:
    """QA5 N-10: the forecast QUESTIONS that carry no bot comment of their own and have no saved text to repair with.

    On a group post a sibling's comment does not count (it must carry this question's marker); a legacy
    ``<post>`` file counts as saved text for every question of a single-question post only. A forecast post the
    plan lists without any question breakdown is checked as one unit, as before.
    """
    out: list[QueueKey] = []
    by_post: dict[int, list[int]] = {}
    for key in present_questions:
        pid, qid = (int(x) for x in key.split("_", 1))
        by_post.setdefault(pid, []).append(qid)
    for pid in set(present_posts) - set(by_post):
        by_post[pid] = []
    for pid, qids in sorted(by_post.items()):
        group = pid in groups
        texts = list(own.get(pid, []))
        if not qids:  # no question breakdown: the post as one unit, any saved text of it counts
            if not any(key[0] == pid for key in saved) and not comment_already_present(None, "", texts, group=False):
                out.append((pid, None))
            continue
        for qid in sorted(qids):
            if (pid, qid) in saved or (not group and (pid, None) in saved):
                continue
            if comment_already_present(qid, "", texts, group=group):
                continue
            out.append((pid, qid))
    return out


def forecast_without_comment(
    forecast_present: Sequence[int], own_comment_posts: set[int], saved: set[int]
) -> list[int]:
    """Posts the bot forecast that carry no bot comment and for which no saved text exists to repair with."""
    return sorted(p for p in set(forecast_present) if p not in own_comment_posts and p not in saved)


QUESTION_MARKER = "<!-- QUESTION_ID={qid} -->"  # metaculus_bot.comment_queue.question_marker; keep in step


def _normalized(text: str) -> str:
    return " ".join(text.split())


def comment_already_present(question_id: int | None, saved_text: str, own_texts: Sequence[str], *, group: bool) -> bool:
    """Is this queued comment already on the post? QA1-11: on a group post, only THIS sub-question's comment counts.

    A single-question post carries one bot comment, so any bot comment on it is this one (the pre-QA1-11 rule,
    also used for a legacy file with no question id). On a group post a sibling sub-question's comment must
    not retire this one: it counts only if it carries this question's marker or is this exact text. A server
    that rewrote the text makes the repair post it once more (a duplicate private comment), never lose it.
    """
    if not own_texts:
        return False
    if question_id is None or not group:
        return True
    marker = QUESTION_MARKER.format(qid=question_id)
    saved = _normalized(saved_text)
    return any(marker in text or _normalized(text) == saved for text in own_texts)


def missing_comment_posts(
    forecast_present: Sequence[int], saved_explanations: Sequence[int], own_comment_posts: set[int]
) -> list[int]:
    """Posts we forecast, hold an unconfirmed explanation for, and have no own comment on."""
    present = set(forecast_present)
    return sorted(p for p in saved_explanations if p in present and p not in own_comment_posts)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


def _pause_before_retry(attempt: int, seconds: float) -> None:
    """QA6 m7: sleep between attempts only; never after the final one (it only delayed the failure)."""
    if attempt < RETRIES - 1:
        time.sleep(seconds)


def _request(method: str, path: str, token: str, params: Mapping[str, Any] | None = None, body: Any = None) -> Any:
    url = f"{API_BASE}{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Authorization": f"Token {token}", "Accept": "application/json", "User-Agent": "forecast-loop-poll"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code in (401, 403, 404):
                raise
            if method != "GET":
                raise  # QA1-15 / QA5 N-17: a POST is never retried here; _post_comment checks before its own retry
            _pause_before_retry(attempt, min(30, 5 * (attempt + 1)) if exc.code == 429 else 2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if method != "GET":
                raise  # QA1-15: a timed-out POST may have been stored; never send it twice
            _pause_before_retry(attempt, 2 * (attempt + 1))
    assert last_error is not None
    raise last_error


def fetch_open_posts(slug: str, token: str) -> list[dict[str, Any]]:
    posts: list[dict[str, Any]] = []
    for page in range(MAX_PAGES):
        data = _request(
            "GET",
            "/posts/",
            token,
            {
                "tournaments": slug,
                "statuses": "open",
                "with_cp": "true",
                "limit": PAGE_SIZE,
                "offset": page * PAGE_SIZE,
            },
        )
        results = (data or {}).get("results") or []
        posts.extend(results)
        if len(results) < PAGE_SIZE:
            break
        time.sleep(REQUEST_SPACING_S)
    return posts


MAX_COMMENT_PAGES = 100  # 10,000 comments per listing; a bound, not an expected size


def fetch_own_comment_posts(token: str, bot_user_id: int) -> set[int]:
    """Post ids carrying a comment by the bot, private listing first (where fresh bot comments live)."""
    return set(fetch_own_comments(token, bot_user_id))


def fetch_own_comments(token: str, bot_user_id: int) -> dict[int, list[str]]:
    """Post id -> the texts of the bot's comments on it (QA1-11 matches a group post's comment to its question)."""
    out: dict[int, list[str]] = {}
    for params in ({"author": bot_user_id, "is_private": "true"}, {"author": bot_user_id}):
        # QA1-10: page through every comment; one page of 100 let an older comment fall off the end, so a
        # confirmed comment could be re-posted as a duplicate and orphan alerts went false.
        for page in range(MAX_COMMENT_PAGES):
            data = _request("GET", "/comments/", token, {**params, "limit": PAGE_SIZE, "offset": page * PAGE_SIZE})
            results = (data or {}).get("results") or []
            for c in results:
                if c.get("on_post") is not None:
                    out.setdefault(int(c["on_post"]), []).append(str(c.get("text") or ""))
            time.sleep(REQUEST_SPACING_S)
            if len(results) < PAGE_SIZE or not (data or {}).get("next"):
                break
    return out


# ---------------------------------------------------------------------------
# subcommands
# ---------------------------------------------------------------------------


def _load_ledger(path: Path) -> dict[str, int]:
    if path.exists():
        try:
            return {str(k): int(v) for k, v in json.loads(path.read_text()).items()}
        except (ValueError, json.JSONDecodeError):
            return {}
    return {}


def cmd_poll(args: argparse.Namespace) -> int:
    token = os.environ.get(args.token_env, "")
    if not token:
        print(f"POLL_ERROR: {args.token_env} is empty", file=sys.stderr)
        return 2
    ledger = _load_ledger(Path(args.ledger)) if args.ledger else {}
    state_file = Path(args.state)
    states = load_states(state_file)  # QA5 N-09: unreadable -> the poll fails (no plan, no forecast)
    now = datetime.now(UTC)
    out: dict[str, Any] = {"polled_at": now.isoformat(), "modes": {}}
    errors = 0
    for spec in args.mode:
        mode, slug = spec.split("=", 1)
        try:
            posts = fetch_open_posts(slug, token)
        except Exception as exc:  # noqa: BLE001 - one dead slug must not hide the others
            errors += 1
            out["modes"][mode] = {"slug": slug, "error": f"{type(exc).__name__}: {exc}"}
            print(f"POLL_ERROR: mode={mode} slug={slug} error={type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        plan = plan_mode(posts, ledger, now, states, reconcile=lambda pid: _request("GET", f"/posts/{pid}/", token))
        if plan["state_updates"]:
            states.update(plan["state_updates"])
            save_states(state_file, states)
        # QA6 m5: the listing stops at MAX_PAGES full pages; a full last page means posts past it were not seen.
        truncated = len(posts) >= MAX_PAGES * PAGE_SIZE
        if truncated:
            print(f"POLL_LISTING_TRUNCATED: mode={mode} slug={slug} open>={len(posts)}", file=sys.stderr)
        out["modes"][mode] = {"slug": slug, "open_posts": len(posts), "listing_truncated": truncated, **plan}
        print(
            f"POLL: mode={mode} slug={slug} open={len(posts)} normal={len(plan['normal'])} "
            f"safe={len(plan['safe_mode'])} batch={len(plan['next_batch'])} deferred={len(plan['deferred_to_next_poll'])} "
            f"held={len(plan['awaiting_visibility'])} abandoned={len(plan['abandoned'])} unknown={len(plan['unknown'])} "
            f"closing_soon_unforecast={','.join(map(str, plan['closing_soon_unforecast'])) or '-'}"
        )
    Path(args.out).write_text(json.dumps(out, indent=2))
    return 3 if errors and errors == len(args.mode) else 0


def cmd_mark_attempted(args: argparse.Namespace) -> int:
    """Record each launched post: per QUESTION in the cached state file (QA5 N-18) when --state and --plan are given
    (the launch time only; QA6 M2: the bot counts the attempt when it reaches the question), else one attempt per
    post in the legacy ledger. A state file that cannot be read or written fails it."""
    ids = [raw.strip() for raw in args.ids.split(",") if raw.strip()]
    if getattr(args, "state", None) and getattr(args, "plan", None):
        state_file = Path(args.state)
        states = load_states(state_file)
        plan = json.loads(Path(args.plan).read_text())
        by_post: dict[str, list[int]] = {}
        for mode in plan.get("modes", {}).values():
            for pid, qids in (mode.get("post_questions") or {}).items():
                by_post.setdefault(str(pid), []).extend(int(q) for q in qids)
        now_epoch = time.time()
        for pid in ids:
            qids = by_post.get(pid)
            if not qids:
                raise SystemExit(f"mark-attempted: post {pid} has no runnable question in the plan")
            for qid in qids:
                # QA6 M2: the launch is recorded (and the file proven writable) here; the attempt itself is counted
                # by the bot when it reaches the question (metaculus_bot.question_state.record_reached).
                entry = states.setdefault(str(qid), {"post": int(pid), "state": ST_NOT_ATTEMPTED})
                entry["launched_at"] = now_epoch
        save_states(state_file, states)
        return 0
    path = Path(args.ledger)
    ledger = _load_ledger(path)
    for raw in ids:
        ledger[raw] = ledger.get(raw, 0) + 1
    path.write_text(json.dumps(ledger, indent=2, sort_keys=True))
    return 0


QueueKey = tuple[int, int | None]


def _load_queue(directory: Path) -> tuple[dict[QueueKey, Path], set[QueueKey]]:
    """QA1-11: one queued ``.md`` per QUESTION (a group post's sub-questions never share a file), plus every
    (post, question) key with any saved text in any state (QA5 N-10: orphans are found per question)."""
    saved: dict[QueueKey, Path] = {}
    any_text: set[QueueKey] = set()
    for path in sorted(directory.iterdir()):
        key = parse_queue_name(path.name)
        if key is None:
            continue
        any_text.add(key)
        if path.name.endswith(".md"):
            saved[key] = path
    return saved, any_text


def _reconcile_queued_off_plan(
    token: str,
    saved: Mapping[QueueKey, Path],
    present: list[int],
    present_questions: set[str],
    groups: set[int],
) -> None:
    """QA5 N-03: read the forecast state of each queued post the poll did not report as forecast.

    One GET per post. A read failure leaves the entry queued (unknown is never "absent" and never "present").
    """
    known = set(present) | {int(k.split("_", 1)[0]) for k in present_questions}
    for pid in sorted({pid for pid, _qid in saved} - known):
        try:
            post = _request("GET", f"/posts/{pid}/", token) or {}
        except Exception as exc:  # noqa: BLE001 - unknown: keep it queued, try again next poll
            print(f"COMMENT_QUEUE_STATE_UNKNOWN: post={pid} error={type(exc).__name__}", file=sys.stderr)
            continue
        if is_group_post(post):
            groups.add(pid)
        for q in questions_on_post(post):
            if bot_forecast_state(q) == FORECAST_PRESENT and q.get("id") is not None:
                present_questions.add(f"{pid}_{int(q['id'])}")
        if post_state(post) == FORECAST_PRESENT:
            present.append(pid)
        time.sleep(REQUEST_SPACING_S)


def _load_queues(directory: Path, fallback_dir: str | None) -> tuple[dict[QueueKey, Path], set[QueueKey]]:
    """QA5 N-04: the primary queue plus the publish wrapper's fallback directory (primary wins on a clash)."""
    saved, any_text = _load_queue(directory)
    fallback = Path(fallback_dir) if fallback_dir else None
    if fallback is not None and fallback.is_dir():
        more, more_text = _load_queue(fallback)
        for key, path in more.items():
            saved.setdefault(key, path)
        any_text |= more_text
    return saved, any_text


def _plan_presence(plan: Mapping[str, Any]) -> tuple[list[int], set[str], set[int]]:
    present: list[int] = []
    present_questions: set[str] = set()
    groups: set[int] = set()
    for mode in plan.get("modes", {}).values():
        present.extend(mode.get("forecast_present", []))
        present_questions.update(mode.get("forecast_present_questions", []))
        groups.update(mode.get("group_posts", []))
    return present, present_questions, groups


def repairs_needed(
    saved: Mapping[QueueKey, Path],
    own: Mapping[int, Sequence[str]],
    present: set[int],
    present_questions: set[str],
    groups: set[int],
) -> list[tuple[QueueKey, Path]]:
    """The queued comments to re-post. A file whose comment is already on the post is retired (``.confirmed``)."""
    todo: list[tuple[QueueKey, Path]] = []
    for (pid, qid), path in saved.items():
        if pid not in present and (qid is None or f"{pid}_{qid}" not in present_questions):
            continue  # nothing forecast to attach the comment to yet
        if comment_already_present(qid, path.read_text(), own.get(pid, []), group=pid in groups):
            path.rename(path.with_suffix(".confirmed"))  # never re-posted
            continue
        todo.append(((pid, qid), path))
    return todo


# Final-QA fix 4: the comment for a published forecast whose explanation was never saved. Value-free on purpose:
# the loop has no explanation to post, and a re-forecast to regenerate one would break one-forecast-per-question.
ORPHAN_PLACEHOLDER = (
    "This forecast was published by an automated forecasting bot. Its written explanation could not be saved "
    "or recovered, so this note stands in for it. The forecast itself is unchanged."
)


def _rejected(exc: BaseException) -> bool:
    """A 4xx answer: the server refused the comment, so nothing was stored and a later retry is safe."""
    return isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500


def _post_comment(
    token: str,
    pid: int,
    text: str,
    *,
    question_id: int | None = None,
    group: bool = False,
    bot_user_id: int | None = None,
) -> None:
    """One comment POST; a 429 is retried only after the bot's own comments show it is not there (QA5 N-17).

    Without the bot's id there is no check, so there is no retry. A failed check raises (unknown: nothing more is
    sent). Any other failure raises at once.
    """
    for attempt in range(RETRIES):
        try:
            _request(
                "POST",
                "/comments/create/",
                token,
                body={"on_post": pid, "text": text, "is_private": True, "included_forecast": True},
            )
            return
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or bot_user_id is None or attempt == RETRIES - 1:
                raise
        time.sleep(min(30, 5 * (attempt + 1)))
        own = fetch_own_comments(token, bot_user_id)
        if comment_already_present(question_id, text, own.get(pid, []), group=group):
            print(f"COMMENT_ALREADY_PRESENT: post={pid} question={question_id}")
            return


# QA6 m3: a comment whose repair failed ambiguously is re-checked this long after, and posted one last time only if the
# bot's own comment listing then shows it absent (so a stored-but-unanswered POST is never duplicated).
REPAIR_RECHECK_S = 6 * 3600


def _recheck_failed_repairs(
    token: str,
    dirs: Sequence[Path],
    own: Mapping[int, Sequence[str]],
    groups: set[int],
    bot_user_id: int | None,
    now: float,
) -> int:
    """QA6 m3: settle each ``.repair_failed`` file older than REPAIR_RECHECK_S. Returns the number that failed again."""
    failed = 0
    for directory in dirs:
        for path in sorted(directory.glob("*.repair_failed")) if directory.is_dir() else []:
            key = parse_queue_name(path.name)
            if key is None or now - path.stat().st_mtime < REPAIR_RECHECK_S:
                continue
            pid, qid = key
            text = path.read_text()
            if comment_already_present(qid, text, own.get(pid, []), group=pid in groups):
                path.rename(path.with_suffix(".confirmed"))
                print(f"COMMENT_REPAIR_RECHECK: post={pid} question={qid} result=present")
                continue
            final = path.with_suffix(".repair_final")
            path.rename(final)  # renamed first: a crash after the POST can never send it again
            try:
                _post_comment(token, pid, text, question_id=qid, group=pid in groups, bot_user_id=bot_user_id)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                final.rename(final.with_suffix(".repair_final_failed"))
                print(
                    f"COMMENT_REPAIR_RECHECK: post={pid} question={qid} result=failed error={type(exc).__name__}",
                    file=sys.stderr,
                )
                continue
            final.rename(final.with_suffix(".repaired"))
            print(f"COMMENT_REPAIR_RECHECK: post={pid} question={qid} result=reposted")
            time.sleep(REQUEST_SPACING_S)
    return failed


def _settle_leftover_finals(dirs: Sequence[Path], own: Mapping[int, Sequence[str]], groups: set[int]) -> int:
    """QA7 n6: a ``.repair_final`` left at the start of a pass is from a run that died between the rename and the POST
    result (the pass is never run twice at once: one loop job at a time). It is settled here, never posted again: the
    bot's own comments show it -> ``.confirmed``; absent -> ``.repair_final_failed``, counted so the loop alerts (the
    POST may or may not have gone out, so a person checks it). Returns the number left failed."""
    failed = 0
    for directory in dirs:
        for path in sorted(directory.glob("*.repair_final")) if directory.is_dir() else []:
            key = parse_queue_name(path.name)
            if key is None:
                continue
            pid, qid = key
            if comment_already_present(qid, path.read_text(), own.get(pid, []), group=pid in groups):
                path.rename(path.with_suffix(".confirmed"))
                print(f"COMMENT_REPAIR_RECHECK: post={pid} question={qid} result=present")
                continue
            failed += 1
            path.rename(path.with_suffix(".repair_final_failed"))
            print(f"COMMENT_REPAIR_RECHECK: post={pid} question={qid} result=interrupted", file=sys.stderr)
    return failed


def _queue_dirs(args: argparse.Namespace) -> list[Path]:
    fallback = getattr(args, "fallback_dir", None)
    return [Path(args.explanations_dir)] + ([Path(fallback)] if fallback else [])


def cmd_repair_comments(args: argparse.Namespace) -> int:
    token = os.environ.get(args.token_env, "")
    directory = Path(args.explanations_dir)
    if not token:
        return 0
    directory.mkdir(parents=True, exist_ok=True)
    saved, any_text = _load_queues(directory, getattr(args, "fallback_dir", None))
    present, present_questions, groups = _plan_presence(json.loads(Path(args.plan).read_text()))
    # QA5 N-03: every queued entry is reconciled by its own post, whatever the open-question poll returned (a
    # post that closed, or a mode whose poll failed, keeps its queued comment working).
    _reconcile_queued_off_plan(token, saved, present, present_questions, groups)
    pending_recheck = any(
        d.is_dir() and (any(d.glob("*.repair_failed")) or any(d.glob("*.repair_final"))) for d in _queue_dirs(args)
    )
    if not present and not present_questions and not pending_recheck:
        return 0
    own = fetch_own_comments(token, args.bot_user_id)
    failed = _settle_leftover_finals(_queue_dirs(args), own, groups)  # QA7 n6: before any POST of this pass
    orphans = questions_without_comment(present_questions, present, own, any_text, groups)
    for pid, qid in orphans:
        print(f"COMMENT_MISSING_NO_TEXT: post={pid} question={qid}")
        # Final-QA fix 4: post a value-free placeholder comment ONCE, never a new prediction. The marker file is
        # written first, so a crash after the POST cannot post it again (it counts as saved text from now on).
        # QA5 N-10: one per QUESTION; on a group post it carries the question's marker.
        stem = f"{pid}_{qid}" if qid is not None else f"{pid}"
        text = ORPHAN_PLACEHOLDER + (f"\n\n{QUESTION_MARKER.format(qid=qid)}" if qid is not None else "")
        marker = directory / f"{stem}.orphan"
        marker.write_text(text)
        try:
            _post_comment(token, pid, text, question_id=qid, group=pid in groups, bot_user_id=args.bot_user_id)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            marker.rename(marker.with_suffix(".orphan_failed"))
            print(f"COMMENT_PLACEHOLDER_FAILED: post={pid} question={qid} error={type(exc).__name__}", file=sys.stderr)
            continue
        print(f"COMMENT_PLACEHOLDER_POSTED: post={pid} question={qid}")
        time.sleep(REQUEST_SPACING_S)
    failed += _recheck_failed_repairs(token, _queue_dirs(args), own, groups, args.bot_user_id, time.time())
    todo = repairs_needed(saved, own, set(present), present_questions, groups)
    for (pid, qid), path in todo:
        try:
            _post_comment(
                token, pid, path.read_text(), question_id=qid, group=pid in groups, bot_user_id=args.bot_user_id
            )
        except Exception as exc:  # noqa: BLE001
            failed += 1
            if not _rejected(exc):
                # QA1-15: the POST may have been stored. Retire the file so the comment is never sent a third time
                # (the publish wrapper's one in-run POST plus this one); the loop alerts on the failure.
                path.rename(path.with_suffix(".repair_failed"))
            print(f"COMMENT_REPAIR_FAILED: post={pid} question={qid} error={type(exc).__name__}", file=sys.stderr)
            continue
        path.rename(path.with_suffix(".repaired"))
        print(f"COMMENT_REPAIRED: post={pid} question={qid}")
        time.sleep(REQUEST_SPACING_S)
    if failed:
        return 4
    return 5 if orphans else 0


def tournament_metadata_alerts(mode: str, slug: str, project: Any, now: datetime) -> list[tuple[str, str, str]]:
    """QA1-02 residual: the slug checked against the API's own tournament metadata, not a plausibility regex.

    The tournament must exist (a 404 is handled by the caller), be open now (its ``start_date`` passed, its
    ``forecasting_end_date`` ahead, and ``is_ongoing`` not false), and carry a forecasting end date at all.
    """
    project = project if isinstance(project, Mapping) else {}
    end = _parse_ts(project.get("forecasting_end_date") or project.get("close_date"))
    start = _parse_ts(project.get("start_date"))
    problem = None
    if end is None:
        problem = ("no-end-date", "has no forecasting end date in the API")
    elif end <= now:
        problem = ("ended", f"stopped taking forecasts on {end.date().isoformat()}")
    elif (start is not None and start > now) or project.get("is_ongoing") is False:
        problem = ("not-open", "is not open yet")
    if problem is None:
        return []
    code, text = problem
    return [
        (
            f"tournament-slug-{code}-{mode}",
            f"tournament-slug-{code}-{mode}-{slug}",
            f"The {mode} tournament slug '{slug}' {text} (Metaculus tournament metadata), so the loop may poll a "
            "tournament with nothing to forecast. Check the repo variable.",
        )
    ]


def preflight_alerts(specs: Sequence[str], token: str, bot_user_id: int | None) -> list[tuple[str, str, str]]:
    """Final-QA fix 6 and the user-id minor: checks made once at loop start, as alert lines (value-free).

    A slug that 404s polls an empty tournament forever and looks like "nothing open". A METACULUS_BOT_USER_ID that
    is not the token's own user makes the comment-repair pass read someone else's comments, so a lost comment is
    never seen. Any other error says nothing here: the per-mode poll-health alert covers a dead API.
    """
    out: list[tuple[str, str, str]] = []
    for spec in specs:
        mode, slug = spec.split("=", 1)
        try:
            project = _request("GET", f"/projects/tournaments/{urllib.parse.quote(slug, safe='')}/", token)
            out.extend(tournament_metadata_alerts(mode, slug, project, datetime.now(UTC)))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                out.append(
                    (
                        f"tournament-slug-404-{mode}",
                        f"tournament-slug-404-{mode}-{slug}",
                        f"The {mode} tournament slug '{slug}' returns 404 from Metaculus, so the loop polls a "
                        "tournament that does not exist and forecasts nothing. Fix the repo variable.",
                    )
                )
        except Exception:  # noqa: BLE001, S110 - a dead API is the poll-health alert's job
            pass
    if bot_user_id is not None:
        try:
            me = _request("GET", "/users/me", token) or {}
        except Exception:  # noqa: BLE001
            me = {}
        actual = me.get("id") if isinstance(me, dict) else None
        if actual is not None and int(actual) != bot_user_id:
            out.append(
                (
                    "bot-user-id-mismatch",
                    f"bot-user-id-mismatch-{bot_user_id}-{actual}",
                    f"vars.METACULUS_BOT_USER_ID is {bot_user_id} but the token belongs to user {actual}: the "
                    "comment-repair pass reads the wrong user's comments, so a lost comment is never re-posted or "
                    "reported. Set the variable to the token's user id.",
                )
            )
    return out


class BotIdError(RuntimeError):
    """QA5 N-21: the bot's own user id could not be established; the loop must not forecast."""


class BotIdTransientError(BotIdError):
    """QA6 M3: ``/users/me`` could not be read (5xx, timeout, transport error): not a verdict on the token."""


# QA6 M3: how long whoami keeps retrying a transient failure, with backoff, before it gives up for this job.
WHOAMI_RETRY_BUDGET_S = 150.0
WHOAMI_FIRST_DELAY_S = 5.0
WHOAMI_MAX_DELAY_S = 40.0


def token_fingerprint(token: str) -> str:
    """A one-way tag for the token: a cached id is reused only for the token it was verified with."""
    return hashlib.sha256(token.encode()).hexdigest()[:16]


def _metaculus_error_body(exc: urllib.error.HTTPError) -> bool:
    """QA7 n4: the 4xx body is Metaculus's own JSON error (Django REST framework: an object with a ``detail``)."""
    try:
        data = json.loads(exc.read() or b"")
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and isinstance(data.get("detail"), str)


def _whoami_once(token: str) -> int:
    try:
        me = _request("GET", "/users/me", token)
    except urllib.error.HTTPError as exc:
        # QA7 n4: only 401, or another 4xx (403...) carrying Metaculus's JSON error, is a verdict on the token. A 408,
        # 429 or 5xx, and a 4xx with an HTML or empty body (an edge proxy or WAF, not the API), is transient.
        if exc.code == 401 or (400 <= exc.code < 500 and exc.code not in (408, 429) and _metaculus_error_body(exc)):
            raise BotIdError(f"/users/me refused the token: HTTP {exc.code}") from exc
        raise BotIdTransientError(f"/users/me unreadable: HTTP {exc.code}") from exc
    except Exception as exc:  # timeouts, transport errors, a body that is not JSON: unknown, never a verdict
        raise BotIdTransientError(f"/users/me unreadable: {type(exc).__name__}") from exc
    actual = me.get("id") if isinstance(me, dict) else None
    if not isinstance(actual, int) or isinstance(actual, bool) or actual <= 0:
        raise BotIdError("/users/me returned no user id")
    return actual


def resolve_bot_user_id(
    token: str,
    configured: int | None,
    *,
    retry_budget_s: float = WHOAMI_RETRY_BUDGET_S,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] | None = None,
) -> int:
    """The bot's user id, derived from ``/users/me`` with the run's own token (fail closed on a verdict).

    Raises BotIdError on a definitive answer: a 401, a 4xx with Metaculus's JSON error (QA7 n4), a 200 with no id,
    or a configured ``METACULUS_BOT_USER_ID`` that disagrees. QA6 M3: a 5xx, a 408/429, a 4xx from an edge proxy
    (no Metaculus error body), a timeout or a transport error is
    retried with backoff for ``retry_budget_s`` and then raises BotIdTransientError. Never falls back to the
    configured value: a wrong id makes the comment-repair pass read another user's comments.
    """
    sleep = sleep or time.sleep
    clock = clock or time.monotonic
    start = clock()
    delay = WHOAMI_FIRST_DELAY_S
    while True:
        try:
            actual = _whoami_once(token)
            break
        except BotIdTransientError as exc:
            if clock() - start + delay > retry_budget_s:
                raise
            print(f"BOT_ID_RETRY: {exc}; retrying in {delay:.0f}s", file=sys.stderr)
            sleep(delay)
            delay = min(delay * 2, WHOAMI_MAX_DELAY_S)
    if configured is not None and configured != actual:
        raise BotIdError(f"configured id {configured} is not the token's user {actual}")
    return actual


def _load_id_cache(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def cmd_whoami(args: argparse.Namespace) -> int:
    """Print the bot's user id (stdout, the id only). Exit 6 on a definitive failure, 7 on a transient one.

    QA6 M3: with ``--cache`` (the encrypted cache), an id verified earlier for the SAME token fingerprint stands in
    for a transient failure, so a short Metaculus blip does not stop the loop. A definitive failure never uses it.
    """
    token = os.environ.get(args.token_env, "")
    if not token:
        print(f"BOT_ID_ERROR: {args.token_env} is empty", file=sys.stderr)
        return 6
    configured = int(args.expect) if args.expect else None
    cache = Path(args.cache) if getattr(args, "cache", None) else None
    fp = token_fingerprint(token)
    try:
        actual = resolve_bot_user_id(token, configured, retry_budget_s=float(args.retry_budget))
    except BotIdTransientError as exc:
        cached = _load_id_cache(cache).get(fp)
        if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
            if configured is not None and configured != cached:
                print(f"BOT_ID_ERROR: configured id {configured} is not the cached id for this token", file=sys.stderr)
                return 6
            print(f"BOT_ID_CACHED: {exc}; using the id verified earlier for this token", file=sys.stderr)
            print(cached)
            return 0
        print(f"BOT_ID_ERROR: {exc} (transient, no cached id for this token)", file=sys.stderr)
        return 7
    except BotIdError as exc:
        print(f"BOT_ID_ERROR: {exc}", file=sys.stderr)
        return 6
    if cache is not None:
        try:
            store = _load_id_cache(cache)
            store[fp] = actual
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(cache.name + ".tmp")
            tmp.write_text(json.dumps(store, sort_keys=True))
            tmp.replace(cache)
        except OSError as exc:
            print(f"BOT_ID_CACHE_UNSAVED: {type(exc).__name__}", file=sys.stderr)
    print(actual)
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    token = os.environ.get(args.token_env, "")
    if not token:
        return 0
    for cond, key, msg in preflight_alerts(args.mode, token, args.bot_user_id):
        print(f"{cond}\t{key}\t{msg}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("poll")
    p.add_argument("--mode", action="append", required=True, help="mode=slug, e.g. tournament=spring-futureeval-2027")
    p.add_argument("--ledger", default=None, help="legacy per-post attempt ledger (optional)")
    p.add_argument("--out", required=True)
    p.add_argument("--token-env", default="METACULUS_TOKEN")
    p.add_argument("--explanations-dir", default=None)
    p.add_argument("--state", required=True, help="the publish path's per-question state file (QA5 N-09)")
    p.set_defaults(func=cmd_poll)
    m = sub.add_parser("mark-attempted")
    m.add_argument("--ledger", default=None, help="legacy per-post ledger (used without --state)")
    m.add_argument("--state", default=None, help="the per-question state file (QA5 N-18)")
    m.add_argument("--plan", default=None, help="the poll's plan (maps each post to its runnable questions)")
    m.add_argument("--ids", required=True)
    m.set_defaults(func=cmd_mark_attempted)
    r = sub.add_parser("repair-comments")
    r.add_argument("--plan", required=True)
    r.add_argument("--explanations-dir", required=True)
    r.add_argument("--bot-user-id", type=int, required=True)
    r.add_argument("--fallback-dir", default=None, help="the publish wrapper's fallback comment directory")
    r.add_argument("--token-env", default="METACULUS_TOKEN")
    r.set_defaults(func=cmd_repair_comments)
    f = sub.add_parser("preflight")
    f.add_argument("--mode", action="append", required=True, help="mode=slug")
    f.add_argument("--bot-user-id", type=int, default=None)
    f.add_argument("--token-env", default="METACULUS_TOKEN")
    f.set_defaults(func=cmd_preflight)
    w = sub.add_parser("whoami")
    w.add_argument("--expect", default="", help="the configured METACULUS_BOT_USER_ID, if any")
    w.add_argument("--token-env", default="METACULUS_TOKEN")
    w.add_argument("--cache", default=None, help="QA6 M3: verified ids by token fingerprint (encrypted cache)")
    w.add_argument("--retry-budget", type=float, default=WHOAMI_RETRY_BUDGET_S, help="seconds to retry a transient")
    w.set_defaults(func=cmd_whoami)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
