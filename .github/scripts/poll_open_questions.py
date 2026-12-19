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
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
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
CLOSING_ALERT_S = 30 * 60
VISIBILITY_HOLD_S = 20 * 60  # a post published here this recently is not re-forecast on an API lag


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


def plan_mode(
    posts: Sequence[Mapping[str, Any]],
    ledger: Mapping[str, int],
    now: datetime,
    recently_published: set[int] | None = None,
) -> dict[str, list[int]]:
    """Split a mode's open posts into run lists. Pure: the tests drive it directly.

    ``recently_published``: posts this runner published within VISIBILITY_HOLD_S. If the API does
    not show them as forecast yet, they are held one poll instead of being forecast again.
    """
    recently_published = recently_published or set()
    closes: dict[int, datetime | None] = {}
    plan: dict[str, Any] = {
        "awaiting_visibility": [],
        "normal": [],
        "safe_mode": [],
        "abandoned": [],
        "unknown": [],
        "forecast_present": [],
        "closing_soon_unforecast": [],
        "unknown_alert": [],
        "group_posts": [],
        "forecast_present_questions": [],
    }
    for post in posts:
        pid = int(post["id"])
        _record_comment_targets(post, pid, plan)
        state = post_state(post)
        if state == FORECAST_PRESENT:
            plan["forecast_present"].append(pid)
            continue
        if state == FORECAST_UNKNOWN:
            # QA1-08: never forecast (fail-shut), but never silent either: the loop alerts on these.
            plan["unknown"].append(pid)
            plan["unknown_alert"].append(pid)
            continue
        close = post_close_time(post, now)
        closes[pid] = close
        if close is not None and close <= now:
            continue  # closed between list and read; nothing to do
        closing_soon = close is not None and (close - now).total_seconds() <= CLOSING_ALERT_S
        if closing_soon:
            # QA1-09: decided BEFORE the visibility hold, so a failed publish near close still alerts
            plan["closing_soon_unforecast"].append(pid)
        if pid in recently_published and not closing_soon:
            plan["awaiting_visibility"].append(pid)
            continue
        attempts = int(ledger.get(str(pid), 0))
        if attempts >= ABANDON_AFTER_ATTEMPTS:
            plan["abandoned"].append(pid)
        elif attempts >= SAFE_MODE_AFTER_ATTEMPTS:
            plan["safe_mode"].append(pid)
        else:
            plan["normal"].append(pid)
    for key in plan:
        plan[key].sort()
    plan.update(next_batch(plan["normal"], plan["safe_mode"], closes))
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
    return {
        "run_order": order,
        "next_batch": batch,
        "next_batch_safe": 1 if batch and batch[0] in safe_set else 0,
        "deferred_to_next_poll": [pid for pid in order if pid not in set(batch)],
    }


def recently_published_posts(directory: Path | None, now_epoch: float) -> set[int]:
    """Posts with an explanation file (any state) written within VISIBILITY_HOLD_S."""
    if directory is None or not directory.is_dir():
        return set()
    out: set[int] = set()
    for path in directory.iterdir():
        key = parse_queue_name(path.name)
        if key is not None and now_epoch - path.stat().st_mtime <= VISIBILITY_HOLD_S:
            out.add(key[0])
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
            if method != "GET" and exc.code != 429:
                raise  # QA1-15: a POST that may have landed is never retried here (a 429 stored nothing)
            time.sleep(min(30, 5 * (attempt + 1)) if exc.code == 429 else 2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if method != "GET":
                raise  # QA1-15: a timed-out POST may have been stored; never send it twice
            time.sleep(2 * (attempt + 1))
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
    ledger = _load_ledger(Path(args.ledger))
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
        recent = recently_published_posts(Path(args.explanations_dir) if args.explanations_dir else None, time.time())
        plan = plan_mode(posts, ledger, now, recent)
        out["modes"][mode] = {"slug": slug, "open_posts": len(posts), **plan}
        print(
            f"POLL: mode={mode} slug={slug} open={len(posts)} normal={len(plan['normal'])} "
            f"safe={len(plan['safe_mode'])} batch={len(plan['next_batch'])} deferred={len(plan['deferred_to_next_poll'])} "
            f"held={len(plan['awaiting_visibility'])} abandoned={len(plan['abandoned'])} unknown={len(plan['unknown'])} "
            f"closing_soon_unforecast={','.join(map(str, plan['closing_soon_unforecast'])) or '-'}"
        )
    Path(args.out).write_text(json.dumps(out, indent=2))
    return 3 if errors and errors == len(args.mode) else 0


def cmd_mark_attempted(args: argparse.Namespace) -> int:
    path = Path(args.ledger)
    ledger = _load_ledger(path)
    for raw in args.ids.split(","):
        raw = raw.strip()
        if raw:
            ledger[raw] = ledger.get(raw, 0) + 1
    path.write_text(json.dumps(ledger, indent=2, sort_keys=True))
    return 0


QueueKey = tuple[int, int | None]


def _load_queue(directory: Path) -> tuple[dict[QueueKey, Path], set[int]]:
    """QA1-11: one queued ``.md`` per QUESTION (a group post's sub-questions never share a file), plus every
    post with any saved text in any state."""
    saved: dict[QueueKey, Path] = {}
    any_text: set[int] = set()
    for path in sorted(directory.iterdir()):
        key = parse_queue_name(path.name)
        if key is None:
            continue
        any_text.add(key[0])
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


def _load_queues(directory: Path, fallback_dir: str | None) -> tuple[dict[QueueKey, Path], set[int]]:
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


def _post_comment(token: str, pid: int, text: str) -> None:
    _request(
        "POST",
        "/comments/create/",
        token,
        body={"on_post": pid, "text": text, "is_private": True, "included_forecast": True},
    )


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
    if not present and not present_questions:
        return 0
    own = fetch_own_comments(token, args.bot_user_id)
    orphans = forecast_without_comment(present, set(own), any_text)
    failed = 0
    for pid in orphans:
        print(f"COMMENT_MISSING_NO_TEXT: post={pid}")
        # Final-QA fix 4: post a value-free placeholder comment ONCE, never a new prediction. The marker file is
        # written first, so a crash after the POST cannot post it again (it counts as saved text from now on).
        marker = directory / f"{pid}.orphan"
        marker.write_text(ORPHAN_PLACEHOLDER)
        try:
            _post_comment(token, pid, ORPHAN_PLACEHOLDER)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            marker.rename(marker.with_suffix(".orphan_failed"))
            print(f"COMMENT_PLACEHOLDER_FAILED: post={pid} error={type(exc).__name__}", file=sys.stderr)
            continue
        print(f"COMMENT_PLACEHOLDER_POSTED: post={pid}")
        time.sleep(REQUEST_SPACING_S)
    todo = repairs_needed(saved, own, set(present), present_questions, groups)
    for (pid, qid), path in todo:
        try:
            _post_comment(token, pid, path.read_text())
        except Exception as exc:  # noqa: BLE001
            failed += 1
            if not _rejected(exc):
                # QA1-15: the POST may have been stored. Retire the file so the comment is never sent a third time
                # (the publish wrapper's one in-run POST plus this one); the loop alerts on the failure.
                path.rename(path.with_suffix(".repair_failed"))
            print(
                f"COMMENT_REPAIR_FAILED: post={pid} question={qid} error={type(exc).__name__}: {exc}", file=sys.stderr
            )
            continue
        path.rename(path.with_suffix(".repaired"))
        print(f"COMMENT_REPAIRED: post={pid} question={qid}")
        time.sleep(REQUEST_SPACING_S)
    if failed:
        return 4
    return 5 if orphans else 0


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
            _request("GET", f"/projects/tournaments/{urllib.parse.quote(slug, safe='')}/", token)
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
    p.add_argument("--ledger", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--token-env", default="METACULUS_TOKEN")
    p.add_argument("--explanations-dir", default=None)
    p.set_defaults(func=cmd_poll)
    m = sub.add_parser("mark-attempted")
    m.add_argument("--ledger", required=True)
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
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
