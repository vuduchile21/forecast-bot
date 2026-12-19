"""QA5 privacy: in a CI context, nothing forecast-bearing reaches the public console (chair decision 3).

The forecast loop already writes the bot's output to a private file and echoes only allowlisted lines
(``.github/scripts/safe_log_filter.py``); it says so with ``FORECAST_STDOUT_IS_PRIVATE=1``. Any OTHER run in CI (a
standalone ``main.py``, a probe) gets the same treatment here: every console log handler keeps only lines the
loop's allowlist passes, the full log goes to a private file, and a probe's JSON result is written to a private
file instead of stdout. Outside CI nothing changes.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

STDOUT_IS_PRIVATE_ENV = "FORECAST_STDOUT_IS_PRIVATE"
_FILTER_SCRIPT = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "safe_log_filter.py"


def in_ci() -> bool:
    return os.getenv("GITHUB_ACTIONS", "").lower() == "true" or os.getenv("CI", "").lower() == "true"


def console_is_public() -> bool:
    return in_ci() and os.getenv(STDOUT_IS_PRIVATE_ENV, "") != "1"


def _allowlist() -> tuple[re.Pattern[str], ...]:
    """The loop's own allowlist; empty (so nothing passes) when the script cannot be loaded: fail closed."""
    try:
        spec = importlib.util.spec_from_file_location("_safe_log_filter", _FILTER_SCRIPT)
        if spec is None or spec.loader is None:
            return ()
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return tuple(module.ALLOWED)
    except (OSError, ImportError, SyntaxError, AttributeError):
        return ()


class AllowlistFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self._allowed = _allowlist()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        return any(p.fullmatch(message) for p in self._allowed)


def private_dir() -> Path:
    raw = os.getenv("FORECAST_CACHE_DIR", "").strip()
    base = Path(raw) / "logs" if raw else Path(os.getenv("RUNNER_TEMP") or tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    return base


def install_ci_log_privacy() -> Path | None:
    """In a public CI console: allowlist every console handler and send the full log to a private file."""
    if not console_is_public():
        return None
    root = logging.getLogger()
    consoles = {id(s) for s in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__) if s is not None}
    for handler in root.handlers:
        if isinstance(handler, logging.StreamHandler) and id(getattr(handler, "stream", None)) in consoles:
            handler.addFilter(AllowlistFilter())
    path = private_dir() / f"private_run_{os.getpid()}.log"
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
    root.addHandler(file_handler)
    return path


def emit_result(result: Any, *, label: str) -> None:
    """Print a probe's JSON result, or in a public CI console write it to a private file and print only its path."""
    text = json.dumps(result, indent=2, default=str)
    if not console_is_public():
        sys.stdout.write(text + "\n")
        return
    path = private_dir() / f"{label}_{os.getpid()}.json"
    path.write_text(text, encoding="utf-8")
    sys.stdout.write(f"PRIVATE_RESULT: label={label} written to a private file (CI console is public)\n")
