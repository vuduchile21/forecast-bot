#!/usr/bin/env python3
"""Print only allowlisted, value-free lines of a bot run log (chair decision 3).

The bot's own log holds research, member reasoning, probabilities and CDF summaries. On a public
repo the Actions log is public, so the forecast loop writes the bot's output to a private file in
the actions/cache directory and echoes ONLY the lines this filter passes: post/question ids, tiers,
statuses, reason codes and counts. Each allowed line must match a fully anchored pattern whose
fields are ids, enumerated words or counts, so a probability or a sentence of reasoning cannot ride
along. Anything else is dropped. Stdlib only; reads stdin or a file argument.

Usage:  python3 .github/scripts/safe_log_filter.py run.log
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Iterator

# Each pattern matches the whole message part of a line (after "... - LEVEL - ").
_ID = r"(?:\d+|None)"
_WORD = r"[a-z_][A-Za-z0-9_:.\-]*"
ALLOWED: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        rf"PUBLISH_STATUS: post={_ID} question={_ID} forecast=ok comment=(?:ok|queued|none)",
        rf"COMMENT_POST_FAILED: post={_ID} attempt=\d+/\d+ error=\w+",
        rf"PUBLISH_SKIPPED_CLOSED: question={_ID} reason={_WORD}",
        # QA7 n1: a floor is announced by a counter only. FLOOR_FORECAST, FLOOR_FORECAST_LLM_FAILED, NEVER_SKIP (floor),
        # NEVER_SKIP_LATE action=floor and TIER tier=FLOOR name the question and stay in the private log: the floor's
        # failure means the public fixed prior was posted on that open question.
        r"FLOOR_USED: count=\d+",
        rf"FORECAST_RECONCILED: post={_ID} question={_ID} landed=true",
        rf"FORECAST_STATE_UNKNOWN: post={_ID} question={_ID}; not posting again",
        rf"FORECAST_STATE_UNKNOWN_AT_DEADLINE: post={_ID} question={_ID} reason=(?:close|run_deadline)",
        # QA6 m2: FLOOR_PRIOR_POSTED is private-only: the prior is fixed in public code, so a question id here would
        # reveal the value posted on an open question. NEVER_SKIP_LATE action=prior is private-only for the same reason.
        rf"NEVER_SKIP_LATE: post={_ID} question={_ID} stage=[a-z_]+ error=\w+ action=(?:prior_disabled|none_no_time)",
        rf"TIER: question={_ID} tier=(?!FLOOR)[A-Z_]+ est=\d+\.\d+ allowance=-?(?:\d+\.\d+|nan) reason={_WORD}",
        rf"QUANT_ROUTE: question={_ID} class={_WORD} series={_WORD}(?:-[A-Z]+)? route={_WORD} reason={_WORD}",
        rf"QUANT_DEFER: question={_ID} reason={_WORD}",
        rf"QUANT_PUBLISH: question={_ID} route=(?:quant_only|blend)(?: members=\d+)?",
        rf"QUANT_SHADOW_SAVED: question={_ID} series={_WORD}(?:-[A-Z]+)?",
        rf"M3_CHECK: question={_ID} llm_status={_WORD} conflicts=\d+ warnings=\d+",
        rf"FINAL_VALIDATION: question={_ID} post={_ID} status=(?:clipped|repaired|floored|unrepairable) rules=[A-Za-z0-9_:,]*",  # QA1-20: TypeError etc.
        rf"FETCH_PARSE_DROP: post_id={_ID} error=\w+",
        r"GOV_BALANCE: ok=(?:true|false) limit=(?:n/a|\d+\.\d+) remaining=(?:n/a|\d+\.\d+) usage=(?:n/a|\d+\.\d+) error=\w+",
        r"GOV_SUMMARY: tiers=[A-Z_=0-9,a-z]+ floor_used=\d+ exhausted=(?:true|false) remaining=(?:n/a|\d+\.\d+) "
        r"allowance=-?\d+\.\d+ expected_llm_questions=\d+",
        r"GOV_CREDIT_EXHAUSTED: reason=\w+; every later question this run uses the FLOOR tier",
        r"GOV_STALE_SEASON_END: status=(?:missing|passed|mismatch); pacing over a full \d+-day season and capping "
        r"the tier at LEAN",
        r"FORK_ALERTS: parse_drops=\d+ comments_queued=\d+ final_validation=\{[a-z': 0-9,]+\}"
        r"(?: stale_season_end=(?:missing|passed|mismatch))?(?: model_probe_fallbacks=\d+)?",
        rf"SHADOW_ARM: question={_ID} post={_ID} arm=(?:current_mix|upstream_parity|critic_b|mc_logpool) "
        r"status=(?:scheduled|skipped|saved|unsaved|failed) reason=[A-Za-z_]+ est=\d+\.\d{4}",
        # edges-2: publish-time numeric repairs, the anchor-date check and the US-government sources (names only).
        rf"NUMERIC_REPAIR: question={_ID} actions=[a-z_,]+",
        rf"FLOOR_PROFILE_MISMATCH: question={_ID} mode_profile=(?:seasonal|minibench|none) "
        r"slug_profile=(?:seasonal|minibench|none)",
        rf"ANCHOR_CHECK: question={_ID} status=[A-Za-z_]+",
        rf"US_GOV_SOURCE: question={_ID} provider=(?:congress_gov|federal_register) status=(?:ok|empty|skipped|error) "
        r"reason=[A-Za-z_]+",
        r"MODEL_PROBE: model=[a-z0-9]+/[a-z0-9._\-]+ status=(?:served|not_served|unknown)",
        r"MODEL_PROBE_FALLBACK: model=[a-z0-9]+/[a-z0-9._\-]+ fallback=[a-z0-9/._\-]+",
        r"FORCE_POSTS: skip guard off for posts=[0-9,]+",
        # QA5 round 2: question states, comment checks, spend caps, transport refusals, the comment-repair pass.
        rf"QUESTION_STATE: question={_ID} post={_ID} state=(?:not_attempted|rejected|unknown|accepted|comment_pending|complete)",
        rf"QUESTION_STATE_WRITE_FAILED: question={_ID} state=[a-z_]+ error=\w+",
        rf"QUESTION_STATE_STALE: post={_ID} question={_ID} left unknown",
        rf"COMMENT_ALREADY_PRESENT: post={_ID}(?: question={_ID})?(?:; not posting again)?",
        rf"COMMENT_STATE_UNKNOWN: post={_ID}; left to the repair queue",
        rf"QUESTION_SPEND_CAP: question={_ID} spent=\d+\.\d+ cap=\d+\.\d+; call refused",
        r"SEASON_SPEND_CAP: remaining=0; call refused",
        r"TRANSPORT_REFUSED: model=[A-Za-z0-9/._:\-?]+ reason=(?:not_openrouter|not_the_donated_key)",
        rf"COMMENT_REPAIRED: post={_ID} question={_ID}",
        rf"COMMENT_REPAIR_FAILED: post={_ID} question={_ID} error=\w+",
        rf"COMMENT_MISSING_NO_TEXT: post={_ID} question={_ID}",
        rf"COMMENT_PLACEHOLDER_POSTED: post={_ID} question={_ID}",
        rf"COMMENT_PLACEHOLDER_FAILED: post={_ID} question={_ID} error=\w+",
        rf"COMMENT_QUEUE_STATE_UNKNOWN: post={_ID} error=\w+",
        rf"QUESTION_STATE_RECONCILE_FAILED: post={_ID} question={_ID} error=\w+",
        r"ONLY_POSTS: requested=[0-9,a-z]+ matched=[0-9,a-z]+ dropped=\d+",
        r"Run completed (?:clean )?with \d+ alertable degradation event\(s\) \(bot=\d+, personal_key_fallback=\d+ of which "
        r"donated_404=\d+, credit=\d+(?: with \d+ credit event\(s\) suppressed until \d{4}-\d{2}-\d{2})?"
        r"(?:, donated_key=\w+)?(?:, mantic_post_drops=\d+)?\); (?:re-raising the forecasting failure so CI marks this "
        r"run red|exiting non-zero so CI marks this run red|every fallback was a suppressed credit event, so this run "
        r"stays green|nothing degraded, so this run stays green|a post-summary check below decides the exit status)\.",
    )
)

_MESSAGE_RE = re.compile(r"^\S+ \S+ - [\w.]+ - [A-Z]+ - (?P<msg>.*)$")


def safe_lines(lines: Iterable[str]) -> Iterator[str]:
    for raw in lines:
        line = raw.rstrip("\n")
        m = _MESSAGE_RE.match(line)
        message = m.group("msg") if m else line
        if any(p.fullmatch(message) for p in ALLOWED):
            yield message


def main(argv: list[str]) -> int:
    stream = open(argv[1], encoding="utf-8", errors="replace") if len(argv) > 1 else sys.stdin  # noqa: SIM115
    try:
        for line in safe_lines(stream):
            print(line)
    finally:
        if stream is not sys.stdin:
            stream.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
