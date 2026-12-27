"""Copy this into an agent that looks things up by date. Standard library only; the span is any Sentry span you opened.

A lookup about a period that has not happened yet works, and answers 0. The agent then reads the 0 as a fact.

    result = fetch(url)                                   # your own tool, after it worked
    status, result = check_dates(url, result, today)      # warn on the result, where the agent reads it
    record_tool_outcome(span, status=status)              # red in Sentry when the answer says nothing

It is for counts of past events. It cannot tell a period from a due date, and it only sees dates written like
2027-01-14 after the "?" of a URL.

To find the runs that already have the problem, no check needed, join two searches in Sentry's trace explorer
("Add cross-event query") and change the month:

    gen_ai.operation.name:invoke_agent bot.evidence_calls:1
    gen_ai.tool.name:fetch bot.tool.status:ok gen_ai.tool.call.arguments:*2027-01*

`bot.evidence_calls` is a number you set on the agent's span: how many of its tool calls returned something it could
use. The search misses runs that made a second usable call. In docs/source_check_test_6.md it missed five of nine.
"""

import re
from datetime import date, timedelta
from typing import Any
from urllib.parse import unquote, urlsplit


def record_tool_outcome(span: Any, *, status: str) -> None:
    span.set_attribute("bot.tool.status", status)
    if status != "ok":
        span.status = "error"
        span.set_attribute("error.type", status)


def check_dates(url: str, result: str, today: date) -> tuple[str, str]:
    days = sorted(re.findall(r"(?<!\d)20\d\d-[01]\d-[0-3]\d(?!\d)", unquote(urlsplit(url).query)))
    limit = (today + timedelta(days=1)).isoformat()  # a day of slack for time zones
    if not days or days[-1] <= limit:
        return "ok", result
    note = f"This runs to {days[-1]}, which hasn't happened yet. A 0 here is not evidence."
    bare = days[0] > limit and len(result) < 200
    return ("empty" if bare else "ok"), f"{note}\n\n{result}"
