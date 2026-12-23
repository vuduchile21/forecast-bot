#!/usr/bin/env python3
"""Alert conditions for the forecast-loop workflow. Stdlib only, value-free output (chair decision 3).

Each subcommand prints zero or more alert lines, ``<condition>\\t<dedup key>\\t<message>``, which the loop's
``alert`` function turns into one open GitHub issue per condition (one comment per key). Nothing here reads or
prints a forecast value, a probability or reasoning: only marker names, post/question ids and counts.

``scan-run``     One bot run's PRIVATE log: degraded forecasting the loop used to log only as a ``::warning``
                 (final-QA fix 1): credit exhaustion, the fixed prior posted, more FLOOR forecasts than the
                 threshold, the donated balance below its floor, and the late never-skip layer (QA1-17), whose
                 message names the action the bot actually took.
``poll-health``  After each poll: a mode whose poll errored for ``--error-polls`` polls in a row, or for longer
                 than ``--error-seconds`` (final-QA fix 3), and an enabled mode that has listed no open post for
                 longer than ``--empty-seconds`` (final-QA fix 6). State persists in ``--state`` (the private
                 cache), so the clocks run across job boundaries.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

Alert = tuple[str, str, str]  # (condition, dedup key, message)

FLOOR_ALERT_THRESHOLD = 2  # more FLOOR forecasts than this in one run is alerted
POLL_ERROR_POLLS = 3  # a mode erroring this many polls in a row is alerted
POLL_ERROR_SECONDS = 3600  # ... or erroring for longer than this
EMPTY_MODE_SECONDS = 72 * 3600  # an enabled mode listing 0 open posts for longer than this is alerted

_ID = r"(?:\d+|None)"
_GOV_EXHAUSTED_RE = re.compile(r"GOV_CREDIT_EXHAUSTED: reason=(\w+)")
_PRIOR_RE = re.compile(rf"FLOOR_PRIOR_POSTED: question=({_ID})")
_FLOOR_RE = re.compile(rf"FLOOR_FORECAST: question=({_ID}) reason=")
_CREDIT_FLOOR_RE = re.compile(r"CREDIT_FLOOR_BREACH: key=donated ")
_RECAPTURE_RE = re.compile(
    r"GOV_SEASON_BASELINE_RECAPTURED: reason=(\w+) old_fp=([0-9a-f,]+|none) new_fp=([0-9a-f]+|none)"
)
_OVERRIDE_RE = re.compile(r"GOV_SEASON_BASELINE_OVERRIDE_IGNORED: reason=(\w+) fp=([0-9a-f]+|none)")
_UNKNOWN_RE = re.compile(rf"FORECAST_STATE_UNKNOWN: post=({_ID}) ")
_UNKNOWN_DEADLINE_RE = re.compile(rf"FORECAST_STATE_UNKNOWN_AT_DEADLINE: post=({_ID}) question={_ID} reason=(\w+)")
_PERSIST_RE = re.compile(rf"COMMENT_PERSIST_FAILED: post=({_ID}) ")
_BASELINE_RE = re.compile(r"GOV_SEASON_BASELINE_UNKNOWN: reason=(\w+)")
_LATE_RE = re.compile(rf"NEVER_SKIP_LATE: post=(\d+) question={_ID} stage=[a-z_]+ error=\w+ action=([a-z_]+)")

_NO_REFORECAST = "Do not forecast these posts again: each question takes one forecast."


def _day(now: datetime) -> str:
    return now.strftime("%Y%m%d")


def _ids(values: Iterable[str]) -> list[str]:
    return sorted({v for v in values if v != "None"}, key=int)


def _late_alerts(lines: Sequence[str], mode: str, now: datetime) -> list[Alert]:
    """QA1-17's layer: the message says what was posted, per the action each post's LAST line names."""
    final: dict[str, str] = {}
    for line in lines:
        m = _LATE_RE.search(line)
        if m:
            final[m.group(1)] = m.group(2)
    if not final:
        return []
    by_action: dict[str, list[str]] = {}
    for post, action in final.items():
        by_action.setdefault(action, []).append(post)
    out: list[Alert] = []
    texts = {
        "floor": "the floor forecast was posted instead, with a comment saying so",
        "prior": "the fixed fallback forecast (the prior) was posted instead, with a comment saying so",
        "prior_disabled": "NOTHING was posted: the floor call failed or had no time and FLOOR_POST_PRIOR is off, "
        "so the loop's retry ledger takes the post over",
        "none_no_time": "NOTHING was posted: the run deadline or the close left no room for a POST, so the loop's "
        "retry ledger takes the post over",
    }
    for action in sorted(by_action):
        posts = ",".join(sorted(by_action[action], key=int))
        what = texts.get(action, f"the late layer reported action={action}")
        if action in ("prior", "floor"):
            # QA6 m2 / QA7 n1: the prior's value is public, and a floor post may fall back to it, so these posts are
            # counted, never named, in public.
            key, who, where = (
                f"never-skip-late-{action}-{_day(now)}-{len(by_action[action])}",
                (f"{len(by_action[action])} post(s)"),
                "the private log",
            )
        else:
            key, who, where = f"never-skip-late-{action}-{posts}", f"Posts {posts}", "the console"
        out.append(
            (
                "never-skip-late",
                key,
                f"{who} ({mode}): a step after the ensemble finished failed (aggregation, comment build or "
                f"final validation); {what} (NEVER_SKIP_LATE action={action} in {where}). Check the private "
                f"log and fix the bug. {_NO_REFORECAST}",
            )
        )
    return out


def _baseline_alerts(lines: Sequence[str], mode: str, now: datetime) -> list[Alert]:
    """QA7 n5: a re-captured season baseline, and an override that cannot be this key's season start."""
    out: list[Alert] = []
    for m in {m.groups() for line in lines if (m := _RECAPTURE_RE.search(line))}:
        reason, old_fp, new_fp = m
        # QA7 n5: loud, with the (one-way, non-secret) key fingerprints, whenever the baseline is re-captured.
        out.append(
            (
                "gov-season-baseline-recaptured",
                f"gov-season-baseline-recaptured-{_day(now)}-{new_fp}",
                f"The season-start usage baseline of the donated key was captured again ({mode}, reason={reason}, "
                f"old key fingerprint {old_fp}, new key fingerprint {new_fp}), not on the season's first run. Spend "
                "before today is not counted against SEASON_MAX_SPEND or the season budget. Set "
                "vars.SEASON_USAGE_BASELINE to this key's usage at the season's start (GOV_SEASON_BASELINE_RECAPTURED "
                "in the private log).",
            )
        )
    for reason, fp in sorted({m.groups() for line in lines if (m := _OVERRIDE_RE.search(line))}):
        out.append(
            (
                "gov-season-baseline-override-ignored",
                f"gov-season-baseline-override-ignored-{_day(now)}-{fp}",
                f"vars.SEASON_USAGE_BASELINE is above the donated key's current usage ({mode}, reason={reason}, key "
                f"fingerprint {fp}), so it cannot be this key's season start (a value left set after a key rotation, "
                "or a typo). It was ignored and the recorded baseline used. Clear or correct the variable.",
            )
        )
    return out


def scan_run(lines: Sequence[str], mode: str, *, floor_threshold: int, now: datetime) -> list[Alert]:
    """Every degraded-forecasting alert one bot run's private log raises."""
    out: list[Alert] = []
    exhausted = sorted({m.group(1) for line in lines if (m := _GOV_EXHAUSTED_RE.search(line))})
    if exhausted:
        out.append(
            (
                "gov-credit-exhausted",
                f"gov-credit-exhausted-{_day(now)}",
                f"The cost governor latched credit exhaustion ({mode}, reason={','.join(exhausted)}): every later "
                "question in the run got the FLOOR tier. Check the donated OpenRouter key's balance and ask "
                "Metaculus for a top-up.",
            )
        )
    priors = _ids(m.group(1) for line in lines if (m := _PRIOR_RE.search(line)))
    if priors:
        # QA6 m2: the prior is fixed in public code, so the public issue carries a count, never the ids.
        out.append(
            (
                "floor-prior-posted",
                f"floor-prior-{_day(now)}-{len(priors)}",
                f"{len(priors)} question(s) ({mode}) got the fixed fallback forecast (the prior), not a model "
                f"forecast. The ids are in the private log only (FLOOR_PRIOR_POSTED). Check it for why. "
                f"{_NO_REFORECAST}",
            )
        )
    floors = _ids(m.group(1) for line in lines if (m := _FLOOR_RE.search(line)))
    if len(floors) > floor_threshold:
        out.append(
            (
                "floor-forecasts",
                f"floor-forecasts-{_day(now)}",
                # QA7 n1: a count only. The ids are in the private log: a public floor id is half of what tells an
                # observer the fixed prior went on an open question.
                f"{len(floors)} questions ({mode}) in one run got the cheap FLOOR forecast instead of the ensemble "
                f"(more than {floor_threshold}; FLOOR_USED in the console). The ids and reasons are in the private "
                f"log only (FLOOR_FORECAST). {_NO_REFORECAST}",
            )
        )
    if any(_CREDIT_FLOOR_RE.search(line) for line in lines):
        out.append(
            (
                "credit-floor",
                f"credit-floor-{_day(now)}",
                "The donated OpenRouter balance is below its early-warning floor (CREDIT_FLOOR_BREACH in the private "
                "log). Ask Metaculus for a top-up before it runs dry.",
            )
        )
    baseline = sorted({m.group(1) for line in lines if (m := _BASELINE_RE.search(line))})
    if baseline:
        out.append(
            (
                "gov-season-baseline-unknown",
                f"gov-season-baseline-unknown-{_day(now)}",
                f"The cost governor could not find the season-start usage baseline of the donated key ({mode}, "
                f"reason={','.join(baseline)}), so season spend cannot be measured. Calls are allowed and only the "
                "key's own limit is a hard ceiling (GOV_SEASON_BASELINE_UNKNOWN in the private log). Set "
                "vars.SEASON_USAGE_BASELINE to the key's usage at the season's start.",
            )
        )
    out += _baseline_alerts(lines, mode, now)
    unknown = _ids(m.group(1) for line in lines if (m := _UNKNOWN_RE.search(line)))
    if unknown:
        out.append(
            (
                "forecast-state-unknown",
                f"forecast-state-unknown-{','.join(unknown)}",
                f"Posts {','.join(unknown)} ({mode}): a forecast POST failed ambiguously and the bot's own forecast "
                "could not be read back, so nothing more was posted (FORECAST_STATE_UNKNOWN). The next poll reads "
                "the forecast state again; if it shows no forecast the post is retried, never sent twice.",
            )
        )
    at_deadline = sorted({(m.group(1), m.group(2)) for line in lines if (m := _UNKNOWN_DEADLINE_RE.search(line))})
    posts = _ids(p for p, _r in at_deadline)
    if posts:
        # QA7 n2: the settle ran out of time (close or run deadline) with the forecast state still unknown.
        out.append(
            (
                "forecast-unknown-at-deadline",
                f"forecast-unknown-at-deadline-{','.join(posts)}",
                f"Posts {','.join(posts)} ({mode}): a forecast POST failed ambiguously and the close or the run "
                f"deadline (reason={','.join(sorted({r for _p, r in at_deadline}))}) ended the read-back before the "
                "bot's forecast could be confirmed (FORECAST_STATE_UNKNOWN_AT_DEADLINE). Nothing more was posted. "
                "Each later poll until close reads the state again. Check the posts by hand.",
            )
        )
    persist = _ids(m.group(1) for line in lines if (m := _PERSIST_RE.search(line)))
    if persist:
        out.append(
            (
                "comment-persist-failed",
                f"comment-persist-failed-{','.join(persist)}",
                f"Posts {','.join(persist)} ({mode}): the comment text could not be written to either queue "
                "directory, so the forecast was NOT posted (fail-closed: a forecast must carry its comment). The "
                "loop's retry ledger tries again; check the runner's disk (COMMENT_PERSIST_FAILED).",
            )
        )
    out.extend(_late_alerts(lines, mode, now))
    return out


def _stamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y%m%dT%H%M")


def poll_health(
    plan: Mapping[str, Any] | None,
    modes: Sequence[str],
    state: dict[str, Any],
    *,
    now: float,
    error_polls: int = POLL_ERROR_POLLS,
    error_seconds: float = POLL_ERROR_SECONDS,
    empty_seconds: float = EMPTY_MODE_SECONDS,
) -> list[Alert]:
    """Update ``state`` in place for one poll and return its alerts. ``plan=None`` is a poll that wrote no plan."""
    out: list[Alert] = []
    planned = (plan or {}).get("modes", {})
    for mode in modes:
        s = state.setdefault(mode, {})
        entry = planned.get(mode)
        if entry is None or entry.get("error"):
            s["error_polls"] = int(s.get("error_polls", 0)) + 1
            s.setdefault("error_since", now)
            since = float(s["error_since"])
            if s["error_polls"] >= error_polls or now - since >= error_seconds:
                out.append(
                    (
                        f"poll-error-{mode}",
                        f"poll-error-{mode}-{_stamp(since)}",
                        f"Polling the {mode} tournament has failed for {s['error_polls']} polls in a row "
                        f"(since {_stamp(since)}Z) while the other modes may look fine, so its questions are not "
                        "being forecast. Check the POLL_ERROR line in the console (token, API or slug).",
                    )
                )
            continue
        s.pop("error_polls", None)
        s.pop("error_since", None)
        if int(entry.get("open_posts", 0)) == 0:
            s.setdefault("empty_since", now)
            since = float(s["empty_since"])
            if now - since >= empty_seconds:
                out.append(
                    (
                        f"no-open-posts-{mode}",
                        f"no-open-posts-{mode}-{_stamp(since)}",
                        f"The {mode} tournament (slug '{entry.get('slug', '')}') has listed 0 open posts since "
                        f"{_stamp(since)}Z, over {int(empty_seconds // 3600)} hours, while enabled. A wrong but "
                        "valid-looking slug looks exactly like this: check the repo variable.",
                    )
                )
        else:
            s.pop("empty_since", None)
    return out


def _print(alerts: Iterable[Alert]) -> None:
    for cond, key, msg in alerts:
        print(f"{cond}\t{key}\t{msg.replace(chr(9), ' ').replace(chr(10), ' ')}")


def cmd_scan_run(args: argparse.Namespace) -> int:
    path = Path(args.log)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines() if path.exists() else []
    _print(scan_run(lines, args.mode, floor_threshold=args.floor_threshold, now=datetime.now(UTC)))
    return 0


def cmd_poll_health(args: argparse.Namespace) -> int:
    plan_path, state_path = Path(args.plan), Path(args.state)
    plan: dict[str, Any] | None = None
    if args.poll_ok and plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text())
        except json.JSONDecodeError:
            plan = None
    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            state = {}
    modes = [m for m in args.modes.split(",") if m]
    alerts = poll_health(plan, modes, state, now=time.time())
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True))
    _print(alerts)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan-run")
    s.add_argument("--log", required=True)
    s.add_argument("--mode", required=True)
    s.add_argument("--floor-threshold", type=int, default=FLOOR_ALERT_THRESHOLD)
    s.set_defaults(func=cmd_scan_run)
    h = sub.add_parser("poll-health")
    h.add_argument("--plan", required=True)
    h.add_argument("--state", required=True)
    h.add_argument("--modes", required=True, help="comma-separated enabled modes, e.g. tournament,minibench")
    h.add_argument("--poll-ok", type=int, choices=(0, 1), required=True, help="1 when the poll command exited 0")
    h.set_defaults(func=cmd_poll_health)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
