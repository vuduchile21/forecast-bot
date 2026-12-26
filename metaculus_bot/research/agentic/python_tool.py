"""Run research programs in an isolated interpreter shared by one question."""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import shutil
import signal
import sys
from pathlib import Path
from tempfile import mkdtemp

from metaculus_bot.constants import (
    PYTHON_DISPATCH_GRACE_S,
    PYTHON_MEMORY_BYTES,
    PYTHON_TIMEOUT_S,
    RESEARCH_WORK_BYTES,
)
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.workspace import PythonWorkspace

# How a refused connection reads from inside the sandbox, whichever HTTP library the program used.
_NETWORK_FAILURE = re.compile(
    r"NameResolutionError\(|gaierror[:(]|\[Errno -\d+\] [^\n]*name|Failed to establish a new connection"
    r"|Could not resolve host|<urlopen error|Cannot connect to host|All connection attempts failed"
)
_URL_IN_CODE = re.compile(r"https?://[^\s'\"\\){}]+")
# urllib3 names the host and the full path, query string included, which the program text often builds in pieces.
_FAILED_REQUEST = re.compile(
    r"HTTP(S?)ConnectionPool\(host='([^']+)', port=\d+\): Max retries exceeded with url: (\S+)"
)
_TRACEBACK = "Traceback (most recent call last):"


# Python prints these between the tracebacks of one chain of exceptions.
_CHAIN_LINKS = (
    "The above exception was the direct cause of the following exception:",
    "During handling of the above exception, another exception occurred:",
)


def _split_final_failure(text: str) -> tuple[str, str]:
    """What the program printed, and the chain of tracebacks that ended it."""
    sections = text.split(_TRACEBACK)
    start = len(sections) - 1
    while start > 1 and sections[start - 1].rstrip().endswith(_CHAIN_LINKS):
        start -= 1
    if start < 1:
        return text, ""
    return _TRACEBACK.join(sections[:start]), _TRACEBACK + _TRACEBACK.join(sections[start:])


def _final_error(traceback: str) -> str:
    """The last exception's own lines: everything after its last indented frame."""
    lines = traceback.rstrip().splitlines()
    last_frame = max((i for i, line in enumerate(lines) if line.startswith((" ", _TRACEBACK))), default=-1)
    return "\n".join(lines[last_frame + 1 :])


def _offline_hint(code: str, output: str) -> str:
    urls = [f"http{s.lower()}://{host}{path}" for s, host, path in _FAILED_REQUEST.findall(output)]
    urls = list(dict.fromkeys(urls or _URL_IN_CODE.findall(code)))
    targets = f" You asked for: {', '.join(urls)}" if urls else ""
    return f"run_python has no network access, so no request from it can work. Call the fetch tool instead.{targets}"


def _with_offline_hint(outcome: ToolOutcome, code: str) -> ToolOutcome:
    """Say that the sandbox is offline, which no library's error does, and drop the kilobytes of its traceback.

    Everything the program printed is kept, and so is a final error of its own that the refusal led to.
    """
    text = outcome.content_markdown
    printed, traceback = _split_final_failure(text) if outcome.status == "error" else (text, "")
    if not _NETWORK_FAILURE.search(traceback or printed):
        return outcome
    final = _final_error(traceback)
    kept = [printed.removeprefix("Python execution failed.").strip()]
    if not _NETWORK_FAILURE.search(final):
        kept.append(final)
    kept.append(_offline_hint(code, text))
    return outcome.model_copy(update={"content_markdown": "\n".join(part for part in kept if part)})


def _usage(root: Path) -> int:
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue  # The running program can remove its own scratch files.
    return total


def _remaining_space(ws: PythonWorkspace) -> int:
    return RESEARCH_WORK_BYTES - _usage(ws.cwd) - _usage(ws.path / "outputs")


async def run_python(code: str, ws: PythonWorkspace, *, timeout_s: float | None = None) -> ToolOutcome:
    timeout = PYTHON_TIMEOUT_S if timeout_s is None else timeout_s
    async with ws.lock:
        try:
            async with asyncio.timeout(timeout + PYTHON_DISPATCH_GRACE_S):
                return await _execute(code, ws, timeout)
        except TimeoutError:
            await ws.aclose()
            return ToolOutcome(content_markdown="Python execution timed out.", method="run_python", status="timeout")


async def _start(ws: PythonWorkspace) -> asyncio.subprocess.Process:
    environment = {
        "LANG": "C.UTF-8",
        "HOME": str(ws.cwd),
        "TMPDIR": str(ws.cwd),
        "MPLBACKEND": "Agg",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "POLARS_MAX_THREADS": "2",
        "POLARS_OVERRIDE_TOTAL_MEMORY_MB": str(PYTHON_MEMORY_BYTES // 1_000_000),
    }
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-u",
        str(Path(__file__).with_name("python_runner.py")),
        str(PYTHON_MEMORY_BYTES),
        str(RESEARCH_WORK_BYTES),
        cwd=ws.cwd,
        env=environment,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    ws.process = process
    return process


async def _execute(code: str, ws: PythonWorkspace, timeout_s: float) -> ToolOutcome:
    space = _remaining_space(ws)
    if space <= 0:
        return ToolOutcome(
            content_markdown="Workspace full. Existing files remain available.", method="run_python", status="error"
        )
    ws.output_count += 1
    name = f"../outputs/{ws.output_count}.txt"
    path = ws.cwd / name
    error = ""
    process = ws.process
    if process is None or process.returncode is not None:
        process = await _start(ws)
    assert process.stdin is not None
    assert process.stdout is not None
    marker = secrets.token_hex(32)
    if ws.spill_path is None:
        ws.spill_path = Path(mkdtemp(prefix=".python-spill-", dir=ws.cwd))
    else:
        ws.spill_path.mkdir()
    spill_dir = ws.spill_path
    try:
        with path.open("wb") as output:
            request = json.dumps({"code": code, "marker": marker, "spill": str(spill_dir), "space": space}) + "\n"
            if process.returncode is None:
                os.kill(process.pid, signal.SIGCONT)
            process.stdin.write(request.encode())
            await process.stdin.drain()
            try:
                async with asyncio.timeout(timeout_s):
                    error = await _collect(process, marker.encode(), output, ws)
            except TimeoutError:
                error = "Python execution timed out. Output is incomplete."
                await ws.aclose()
    except (asyncio.CancelledError, OSError):
        await ws.aclose()
        path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(spill_dir)
    if _remaining_space(ws) < 0 or (process.returncode == -signal.SIGXFSZ):
        error = "Workspace limit reached. Output may be incomplete."
    return _with_offline_hint(_outcome(ws, path, name, error), code)


def _outcome(ws: PythonWorkspace, path: Path, name: str, error: str) -> ToolOutcome:
    size = path.stat().st_size
    limit = max(64, ws.max_result_chars - 800)
    clipped = size > limit
    with path.open("rb") as source:
        if clipped:
            half = limit // 2
            head = source.read(half)
            source.seek(-half, os.SEEK_END)
            body = head + f"\n[… {size - half * 2} bytes omitted, read {name} …]\n".encode() + source.read()
        else:
            body = source.read()
    text = body.decode(errors="replace")
    if error:
        text = error + "\n" + text
    if not clipped:
        path.unlink()
    return ToolOutcome(
        content_markdown=text,
        method="run_python",
        status="error" if error else "ok",
        truncated=clipped,
        local_file=name if clipped else None,
    )


async def _collect(process: asyncio.subprocess.Process, marker: bytes, output, ws: PythonWorkspace) -> str:
    assert process.stdout is not None
    pending = b""
    while True:
        try:
            chunk = await asyncio.wait_for(process.stdout.read(65536), 0.1)
        except TimeoutError:
            chunk = None
        if chunk == b"":
            output.write(pending)
            await process.wait()
            if process.returncode == -signal.SIGXFSZ:
                return "Workspace limit reached. Output may be incomplete."
            return f"Python exited with status {process.returncode}."
        if chunk:
            pending += chunk
            index = pending.find(marker)
            if index >= 0:
                output.write(pending[:index])
                return await _finish(process, pending[index + len(marker) :])
            keep = min(len(pending), len(marker) - 1)
            while keep and not marker.startswith(pending[-keep:]):
                keep -= 1
            output.write(pending[:-keep] if keep else pending)
            output.flush()
            pending = pending[-keep:] if keep else b""
        if await asyncio.to_thread(_remaining_space, ws) < 0:
            await ws.aclose()
            return "Workspace limit reached. Output may be incomplete."


async def _finish(process: asyncio.subprocess.Process, status: bytes) -> str:
    assert process.stdout is not None
    while len(status) < 2:
        more = await process.stdout.read(2 - len(status))
        if not more:
            await process.wait()
            return f"Python exited with status {process.returncode}."
        status += more
    os.kill(process.pid, signal.SIGSTOP)
    # Wait for the kernel to stop every thread before a queued cell can resume them.
    await asyncio.to_thread(os.waitid, os.P_PID, process.pid, os.WSTOPPED)
    return "Python execution failed." if status[:1] == b"1" else ""
