"""Metric test-of-the-test on a KNOWN Student-t(3) random walk.

Synthetic resolved questions (numeric + binary, three independent coins) go through the full G2
pipeline: classifier -> guarded fetch -> quant core -> platform scores -> per-class pass rule.
  * the correct model (quant core, unmodified) must PASS against a deliberately narrow baseline
    (the true predictive distribution squeezed to 0.5x);
  * a deliberately narrow model (quant core squeezed to 0.6x) must FAIL against the correct
    baseline (the true predictive distribution, by Monte Carlo of the known walk, independent of core).
Fixed seed 0. Over seeds 0-11 the correct model passed 11/12 (seed 1 missed 03b rule 4 by 0.003)
and the narrow model failed 12/12 (README, "Test-of-the-test evidence").
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pytest

from backtest import sources
from backtest.classifier import classify
from backtest.net import Http
from backtest.run_g2 import render_markdown, run, run_g2a
from backtest.scoring import bootstrap_ci, decide, g2a_adjusted, g2a_literal_ok
from backtest.synthetic import SyntheticCoinbase, make_universe, make_walk, narrow_model


def _run(baseline: str, override=None, seed: int = 0):
    walks, qs, now = make_universe(seed=seed, baseline=baseline)
    srcs: dict[str, Any] = dict(sources.SOURCES)  # the synthetic feed stands in for Coinbase
    srcs["coinbase"] = SyntheticCoinbase(walks)
    return run(qs, Http(None, offline=True), sources=srcs, now=now, geocoder=lambda p: None, model_override=override)


@pytest.fixture(scope="module")
def correct_vs_narrow():
    return _run("narrow")


@pytest.fixture(scope="module")
def narrow_vs_correct():
    return _run("true", override=narrow_model(0.6))


def test_correct_model_passes_against_narrow_baseline(correct_vs_narrow):
    res = correct_vs_narrow
    assert res["skips"] == {"scored": 195}
    c = res["classes"]["crypto"]
    v, s = c["verdict"], c["summary"]
    assert v["status"] == "PASS", v["checks"]
    assert v["passes"] is True
    assert s["primary"] == "cp" and s["vs"]["cp"]["mean_nats"] > 0
    assert s["vs"]["cp"]["ci"]["90"][0] > 0  # clearly better, not just by luck
    assert v["alt_passes"] is True  # the task brief's fallback rule agrees
    assert c["g2a"]["n"] == 498 and g2a_adjusted(c["g2a"])["ok"] and abs(c["g2a"]["cov90"] - 0.90) < 0.04
    # the guard was exercised: the synthetic source serves whole series, the future part is dropped
    assert s["leak_excluded"]["coinbase"] > 0


def test_narrow_model_fails_against_correct_baseline(narrow_vs_correct):
    c = narrow_vs_correct["classes"]["crypto"]
    v, s = c["verdict"], c["summary"]
    assert v["status"] == "FAIL" and v["passes"] is False
    checks = {k: ok for k, (ok, _) in v["checks"].items()}
    assert checks["3_delta_vs_cp"] is False and s["vs"]["cp"]["mean_nats"] < 0
    assert checks["4_cov90"] is False and s["cov90"] < 0.82
    assert checks["1_g2a"] is False and c["g2a"]["cov90"] < 0.82
    assert v["alt_passes"] is False


def test_report_renders(correct_vs_narrow, tmp_path):
    md = render_markdown(correct_vs_narrow)
    assert "| crypto | 195 | 75 | cp |" in md and "**PASS**" in md


def test_g2a_literal_rule_is_anticonservative_and_adjusted_is_not():
    """Why the harness gates on the overlap-adjusted G2a rule: on 12 independent t3 series the correct
    model fails 03b's literal rule often; the adjusted rule passes it and still fails a 0.6x model."""
    p = classify(
        {
            "title": "What will the closing price of BTC-USD on Coinbase be on December 26, 2026?",
            "type": "numeric",
            "open_time": "2026-12-15T00:00:00Z",
        }
    )
    lit, adj, adj_narrow = [], [], []
    for seed in range(12):
        w = make_walk(seed=100 + seed)
        srcs: dict[str, Any] = dict(sources.SOURCES)  # the synthetic feed stands in for Coinbase
        srcs["coinbase"] = SyntheticCoinbase(w)
        now = w.start + timedelta(days=w.log_price.size + 1)
        g = run_g2a(
            "crypto",
            [p],
            Http(None, offline=True),
            sources=srcs,
            now=now,
            n=500,
            rng=np.random.default_rng(seed),
            override=None,
            strict=False,
        )
        gn = run_g2a(
            "crypto",
            [p],
            Http(None, offline=True),
            sources=srcs,
            now=now,
            n=500,
            rng=np.random.default_rng(seed),
            override=narrow_model(0.6),
            strict=False,
        )
        assert g is not None and gn is not None  # None only for a family run_g2a does not replay
        lit.append(g2a_literal_ok(g))
        adj.append(g2a_adjusted(g)["ok"])
        adj_narrow.append(g2a_adjusted(gn)["ok"])
    assert sum(adj) == 12
    assert sum(adj_narrow) == 0
    assert sum(lit) <= 9  # the literal rule fails a calibrated model on a sizable share of series


def test_pass_rule_edges():
    base = {
        "n": 20,
        "n_binary": 0,
        "n_cal": 20,
        "cov50": 0.5,
        "cov90": 0.9,
        "primary": "cp",
        "outliers": [],
        "vs": {"cp": {"n": 20, "mean_nats": 0.05, "mean_points": 2.5, "ci": {"90": (0.01, 0.09), "95": (0.0, 0.1)}}},
    }
    g = {"n": 500, "n_eff": 500, "cov50": 0.5, "cov90": 0.9, "chi2_p": 0.5, "pit_deciles": [0.1] * 10}
    assert decide(base, g).status == "PASS"
    assert decide({**base, "n": 11}, g).status == "SHADOW"  # 03b rule 2: below 12 -> shadow only
    worse_t = {
        **base,
        "vs": {
            **base["vs"],
            "template": {
                "n": 20,
                "mean_nats": -0.01,
                "mean_points": -0.5,
                "ci": {"90": (-0.05, 0.03), "95": (-0.06, 0.04)},
            },
        },
    }
    assert decide(worse_t, g).status == "FAIL"  # 03b rule 3: must beat every retrievable baseline
    assert decide({**base, "cov90": 0.70}, g).status == "FAIL"  # rule 4
    assert decide(base, {**g, "cov90": 0.80}).status == "FAIL"  # rule 1
    assert decide(base, None, g2a_required=False).status == "PASS"  # IPCA: monthly, no G2a


def test_bootstrap_ci_brackets_mean():
    x = np.random.default_rng(0).normal(0.1, 1.0, 400)
    ci = bootstrap_ci(x)
    assert ci["95"][0] < ci["90"][0] < x.mean() < ci["90"][1] < ci["95"][1]
