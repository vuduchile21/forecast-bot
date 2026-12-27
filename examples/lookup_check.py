"""Copy this into an agent that looks things up by date. Standard library only; the span is any
Sentry span you opened with version 3 of the Python SDK.

A lookup about a period that has not happened yet works, and answers 0. The agent then reads the 0 as a fact, or makes
up a number because it has nothing else.

    result = fetch(url)                                   # your own tool, after it worked
    status, result = check_dates(url, result, today)      # warn on the result, where the agent reads it
    record_tool_outcome(span, status=status)              # red in Sentry when the answer says nothing

The warning is the one tested in docs/source_check_test_6.md. It is for counts of past events. It cannot tell a period
from a due date, and it only sees dates written like 2027-01-14 after the "?" of a URL. An agent can still ignore it.

TO FIND THE RUNS THAT ALREADY HAVE THE PROBLEM, no check needed, join two searches in Sentry's trace explorer
(the "+" right of the search bar). Put in the month to look for:

    gen_ai.operation.name:invoke_agent tags[bot.evidence_calls,number]:1
    gen_ai.tool.name:fetch bot.tool.status:ok gen_ai.tool.call.arguments:*2027-01*

Keep the `tags[...,number]` part. Plain `bot.evidence_calls:1` finds nothing, because the value is a number.

Your spans need:
- the usual `gen_ai.operation.name` and `gen_ai.tool.name`
- `gen_ai.tool.call.arguments`, the arguments of each tool call. That is content, so decide if you want to send it.
- `bot.tool.status` on each tool span, set below
- `bot.evidence_calls` on the agent's span, a number: how many of its tool calls returned something it could use

It is an alarm, not a full count. A run that made a second usable call is missed. In that test the
search missed five of the nine runs that took the 0 as evidence.
"""

import re
from datetime import date, timedelta
from typing import Any
from urllib.parse import unquote, urlsplit

BARE_ANSWER = 200  # characters. An answer shorter than this is taken as a bare count. Set it for your own API.


def record_tool_outcome(span: Any, *, status: str) -> None:
    span.set_attribute("bot.tool.status", status)
    if status != "ok":
        span.status = "error"
        span.set_attribute("error.type", status)


def check_dates(url: str, result: Any, today: date) -> tuple[str, str]:
    result = str(result)
    days = sorted(re.findall(r"(?<!\d)20\d\d-[01]\d-[0-3]\d(?!\d)", unquote(urlsplit(url).query)))
    limit = (today + timedelta(days=1)).isoformat()  # a day of slack for time zones
    if not days or days[-1] <= limit:
        return "ok", result
    note = (
        f"Today is {today} and this request runs to {days[-1]}, so some or all of that period has not happened yet. "
        "Whatever it returned, a count of 0 included, is not evidence about those days. "
        "Ask for past periods to get a base rate."
    )
    bare = days[0] > limit and len(result) < BARE_ANSWER
    return ("empty" if bare else "ok"), f"{note}\n\n{result}"
