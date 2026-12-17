"""The harness's score copies agree with nostream's own scoring_common (when the repo is present)."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from backtest import scoring
from backtest._core import core

_ROOT = Path(__file__).resolve().parents[2]
# dev layout: <root>/nostream/metaculus_bot; integrated layout: <repo>/metaculus_bot
NOSTREAM = next(
    (p for p in (_ROOT / "nostream" / "metaculus_bot", _ROOT / "metaculus_bot") if (p / "scoring_common.py").is_file()),
    _ROOT / "metaculus_bot",
)


@pytest.fixture
def nostream_scoring():
    if not (NOSTREAM / "scoring_common.py").is_file():
        pytest.skip("nostream checkout not present")
    saved = {k: v for k, v in sys.modules.items() if k == "metaculus_bot" or k.startswith("metaculus_bot.")}
    pkg = types.ModuleType("metaculus_bot")
    pkg.__path__ = [str(NOSTREAM)]  # namespace stub: skips the package __init__ (it imports the whole bot)
    sys.modules["metaculus_bot"] = pkg
    try:
        yield importlib.import_module("metaculus_bot.scoring_common")
    finally:
        for k in [k for k in sys.modules if k == "metaculus_bot" or k.startswith("metaculus_bot.")]:
            del sys.modules[k]
        sys.modules.update(saved)


def test_binary_matches_nostream(nostream_scoring):
    for p in (0.0, 0.02, 0.3, 0.5, 0.97, 1.0):
        for y in (True, False):
            assert scoring.binary_log_score(p, y) == pytest.approx(nostream_scoring.binary_log_score(p, y))


@pytest.mark.parametrize("zp", [None, 0.0, -1.0])
@pytest.mark.parametrize("ol,ou", [(True, True), (False, True), (True, False), (False, False)])
def test_numeric_matches_nostream(nostream_scoring, zp, ol, ou):
    lo, hi = 1.0, 9.0
    rng = np.random.default_rng(1)
    dist = core.fit_change_distribution(np.exp(np.cumsum(rng.normal(0, 0.02, 400))) * 5, 10.0)
    cdf = core.cdf_on_grid(dist, lower=lo, upper=hi, open_lower=ol, open_upper=ou, zero_point=zp)
    for y in (0.5, 1.0, 2.3, 5.0, 8.99, 9.0, 12.0):
        a = scoring.numeric_log_score(cdf, y, lo, hi, open_lower_bound=ol, open_upper_bound=ou, zero_point=zp)
        b = nostream_scoring.numeric_log_score(cdf, y, lo, hi, open_lower_bound=ol, open_upper_bound=ou, zero_point=zp)
        assert a == pytest.approx(b)


def test_units_and_resolution_coercion():
    q = {"type": "numeric", "resolution": "above_upper_bound", "scaling": {"range_min": 0, "range_max": 10}}
    assert scoring.resolution_value(q) == 11.0
    assert scoring.resolution_value({**q, "resolution": "annulled"}) is None
    assert scoring.points_to_nats(50.0, "numeric") == pytest.approx(1.0)
    assert scoring.points_to_nats(100.0, "binary") == pytest.approx(np.log(2))


def test_randomized_pit_is_uniform_for_counts():
    d = core.CountDist(mean=4.0, var=6.0)
    rng = np.random.default_rng(0)
    r = 4.0**2 / 2.0
    ys = rng.negative_binomial(r, r / (r + 4.0), size=4000)
    u = np.array([scoring.pit(d, {"type": "discrete", "resolution": str(y)}, rng) for y in ys])
    h = np.histogram(u, 10, (0, 1))[0] / u.size
    assert np.all(np.abs(h - 0.1) < 0.02)
    c50, c90 = zip(*[scoring.coverage_flags(x) for x in u], strict=True)
    assert abs(np.mean(c90) - 0.9) < 0.02 and abs(np.mean(c50) - 0.5) < 0.03
