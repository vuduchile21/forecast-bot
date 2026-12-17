"""Load the M2 math core (quant/core.py) without importing any package __init__.

The harness is developed next to ``quant/core.py`` and later copied into the bot repo, where the
core is expected at ``metaculus_bot/quant/core.py``. Importing it as ``metaculus_bot.quant.core``
would run ``metaculus_bot/__init__.py`` and pull in the whole bot's dependencies, so the file is
loaded by path instead. Search order:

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


def load_core() -> ModuleType:
    if "_g2_quant_core" in sys.modules:
        return sys.modules["_g2_quant_core"]
    for path in _candidates():
        if path.is_file():
            spec = importlib.util.spec_from_file_location("_g2_quant_core", path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules["_g2_quant_core"] = mod  # dataclasses need the module registered
            spec.loader.exec_module(mod)
            mod.__g2_path__ = str(path)
            return mod
    raise ImportError(f"quant core not found; tried {[str(p) for p in _candidates()]} (set QUANT_CORE_PATH)")


core = load_core()
