"""Watch a practice run in a terminal: every span the bot opens for Sentry, printed as it starts and ends.

It wraps the function that opens spans and changes nothing the agent sees. The workflow films the terminal with it.
    python live_view.py --question crossref > run.log 2>&1      (the view goes to the terminal, the log to the file)
"""

from __future__ import annotations

import json
import os
import re
import sys
import textwrap
import threading
import time
from contextlib import contextmanager
from typing import Any

from metaculus_bot import agent_tracing
from scripts import practice_run

ARMS = {"none": "no fix", "prompt": "warning in the prompt", "check": "date check on the lookup"}
WIDTH = 94
START = time.monotonic()
TTY = open(os.getenv("LIVE_TTY", "/dev/tty"), "w", buffering=1)  # noqa: SIM115
LOCK = threading.Lock()
GREY, RED, GREEN, YELLOW, BLUE, BOLD, OFF = (f"\033[{c}m" for c in ("90", "91", "92", "93", "94", "1", "0"))
waiting: list[tuple[str, float]] = []


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def say(text: str, color: str = "", *, lines: int = 4, stamp: bool = False) -> None:
    text = re.sub(r"\s+", " ", text).strip()
    wrapped = textwrap.wrap(text, WIDTH) or [""]
    if len(wrapped) > lines:
        wrapped = [*wrapped[:lines]]
        wrapped[-1] = wrapped[-1][: WIDTH - 4] + " ..."
    with LOCK:
        TTY.write("\r\033[K")
        for i, line in enumerate(wrapped):
            lead = clock(time.monotonic() - START) if stamp and i == 0 else "     "
            TTY.write(f"{GREY}{lead}{OFF}  {color}{line}{OFF}\n")


def tick() -> None:
    while True:
        time.sleep(1)
        if waiting:
            what, since = waiting[-1]
            with LOCK:
                TTY.write(
                    f"\r\033[K{GREY}{clock(time.monotonic() - START)}  {what} {clock(time.monotonic() - since)}{OFF}"
                )


def show_reply(raw: Any) -> None:
    for message in json.loads(raw or "[]"):
        for part in message["parts"]:
            if part["type"] == "reasoning":
                say("thinks: " + part["content"], GREY, lines=5, stamp=True)
            elif part["type"] == "text":
                say("writes: " + part["content"], lines=9, stamp=True)


def show_result(attributes: dict[str, Any]) -> None:
    status = str(attributes.get("bot.tool.status"))
    # Skip the tool's own header lines.
    body = str(attributes.get("gen_ai.tool.call.result", ""))
    body = body.split("\n\n", 1)[-1] if body.startswith("tool:") else body
    say(f"{status}: {body}", GREEN if status == "ok" else RED, lines=5)


real_start = agent_tracing._start


@contextmanager
def watched(operation: str, target: str, attributes: dict[str, Any]) -> Any:
    with real_start(operation, target, attributes) as span:
        if operation == "invoke_agent":
            say(f"--- {target} ---", BOLD + YELLOW)
        elif operation == "chat":
            waiting.append(("model is working", time.monotonic()))
        else:
            say(f"calls {target}: {attributes.get('gen_ai.tool.call.arguments', '')}", BLUE, lines=4, stamp=True)
        try:
            yield span
        finally:
            if operation == "chat":
                waiting.pop()
                show_reply(span.get_attributes().get("gen_ai.output.messages"))
            elif operation == "execute_tool":
                show_result(dict(span.get_attributes()))


real_parse = practice_run.parse_structured_block


def parsed(reply: Any, kind: str) -> Any:
    block = real_parse(reply, kind)
    found = block.model_dump(mode="json") if block is not None else None
    say("FINAL FORECAST " + json.dumps(found), BOLD + YELLOW, lines=6, stamp=True)
    return block


if __name__ == "__main__":
    agent_tracing._start = watched
    practice_run.parse_structured_block = parsed
    name = sys.argv[sys.argv.index("--question") + 1]
    TTY.write("\033[2J\033[H")
    say(practice_run.practice_questions()[name].question_text, BOLD)
    say(f"Version: {ARMS.get(os.getenv('PRACTICE_ARM', ''), 'local')}. Model: gpt-oss-20b on a free GitHub CPU.", GREY)
    threading.Thread(target=tick, daemon=True).start()
    practice_run.main()
