"""Load the M2 math core (quant/core.py) without importing any package __init__.

The harness is developed next to ``quant/core.py`` and later copied into the bot repo, where the
core is expected at ``metaculus_bot/quant/core.py``. Importing it as ``metaculus_bot.quant.core``
would run ``metaculus_bot/__init__.py`` and pull in the whole bot's dependencies, so the file is
loaded by path instead. ``series_patterns.py`` (stdlib only), the market/launch patterns the live
classifier also uses, is loaded the same way from the same directory. Search order:

1. ``$QUANT_CORE_PATH`` (explicit override)
2. ``<repo>/metaculus_bot/quant/core.py`` (integrated layout)
3. ``<repo>/quant/core.py`` (development layout, ``backtest/`` and ``quant/`` side by side)
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent


def _candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("QUANT_CORE_PATH")
    if env:
        out.append(Path(env))
    out += [_REPO / "metaculus_bot" / "quant" / "core.py", _REPO / "quant" / "core.py"]
    return out


def _load(name: str, paths: list[Path]) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    for path in paths:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(name, path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod  # dataclasses need the module registered
            spec.loader.exec_module(mod)
            return mod
    raise ImportError(f"{name}: not found; tried {[str(p) for p in paths]}")


def load_core() -> ModuleType:
    return _load("_g2_quant_core", _candidates())


def load_series_patterns() -> ModuleType:
    """The series patterns the live classifier uses (``series_patterns.py`` next to the core): one copy, no drift."""
    return _load("_g2_series_patterns", [p.with_name("series_patterns.py") for p in _candidates()])


core = load_core()
patterns = load_series_patterns()
