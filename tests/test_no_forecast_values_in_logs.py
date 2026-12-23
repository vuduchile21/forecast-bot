"""Chair decision 3: nothing forecast-bearing is public while a question is open.

Three layers, each tested here:
1. a lint over every logging call in the publish path: no argument may reference a forecast-bearing
   name (the prediction, the CDF, the comment text, the reasoning, the report object);
2. ``.github/scripts/safe_log_filter.py``, the only route from the bot's private log to the public
   Actions console, passes ids/statuses/counts and drops everything else;
3. an end-to-end run whose full log, once filtered, contains no trace of the posted value.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import sys
from pathlib import Path

import pytest

from metaculus_bot.quant.routing import QuantMode
from tests.quant.test_quant_e2e import FakeHttp, _bot, _btc_binary
from tests.quant.test_quant_e2e import wire as wire  # the fixture, re-exported for this module

REPO = Path(__file__).resolve().parents[1]

PUBLISH_PATH_MODULES = (
    "metaculus_bot/publish_hardening.py",
    "metaculus_bot/publish_gate.py",
    "metaculus_bot/final_validation.py",
    "metaculus_bot/comment_queue.py",
    "metaculus_bot/floor_prior.py",
    "metaculus_bot/quant/shadow.py",
    "metaculus_bot/cost_governor.py",
    # edges-1: shadow arms hold forecasts for open questions; their log calls carry ids, statuses and costs only.
    "metaculus_bot/shadow_arms/core.py",
    "metaculus_bot/shadow_arms/runner.py",
    "metaculus_bot/shadow_arms/critic.py",
    "metaculus_bot/model_probe.py",
    # edges-2: publish-time numeric repairs; their log calls carry ids and step names only.
    "metaculus_bot/numeric/publish_repairs.py",
    "metaculus_bot/numeric/seasonal_floor.py",
    "metaculus_bot/numeric/tail_consistency.py",
    "metaculus_bot/research/anchor_date.py",
    "metaculus_bot/research/us_gov_sources.py",
)
FORBIDDEN_NAMES = frozenset(
    {
        "prediction",
        "prediction_value",
        "predictions",
        "cdf",
        "repaired",
        "explanation",
        "comment_text",
        "text",
        "reasoning",
        "probability",
        "probs",
        "payload",
        "value",
        "record",
        "report",
        "declared_percentiles",
        # edges-1: shadow arms' and the critic's forecast-bearing names
        "forecast",
        "members",
        "baseline",
        "critique",
    }
)
_LOG_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical", "log"})


def _log_calls(tree: ast.AST) -> list[ast.Call]:
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _LOG_METHODS:
            owner = node.func.value
            if isinstance(owner, ast.Name) and owner.id in {"logger", "logging", "log"}:
                calls.append(node)
    return calls


def _referenced_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


@pytest.mark.parametrize("rel_path", PUBLISH_PATH_MODULES)
def test_publish_path_log_calls_carry_no_forecast_values(rel_path: str) -> None:
    tree = ast.parse((REPO / rel_path).read_text())
    offenders = []
    for call in _log_calls(tree):
        args = [*call.args, *(kw.value for kw in call.keywords)]
        hits = set().union(*(_referenced_names(a) for a in args)) & FORBIDDEN_NAMES if args else set()
        if hits:
            offenders.append(f"{rel_path}:{call.lineno} logs {sorted(hits)}")
    assert offenders == [], offenders


def test_the_lint_catches_a_planted_leak() -> None:
    planted = ast.parse(
        'logger.info("posted %s", report.prediction)\nlogger.info(f"cdf={cdf}")\nlogger.info("ok %s", qid)'
    )
    flagged = [c for c in _log_calls(planted) if _referenced_names(c) & FORBIDDEN_NAMES]
    assert len(flagged) == 2


# ----------------------------------------------------------------------------------- the filter


def _load_filter():
    spec = importlib.util.spec_from_file_location("safe_log_filter", REPO / ".github/scripts/safe_log_filter.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["safe_log_filter"] = module
    spec.loader.exec_module(module)
    return module


PREFIX = "2026-12-16 01:02:03,456 - metaculus_bot.forecaster - INFO - "
KEPT = [
    "PUBLISH_STATUS: post=11001 question=1001 forecast=ok comment=ok",
    "PUBLISH_STATUS: post=11001 question=1001 forecast=ok comment=queued",
    "TIER: question=1001 tier=LEAN est=0.1100 allowance=0.1312 reason=fits",
    "FLOOR_USED: count=1",
    "QUANT_ROUTE: question=7001 class=price_rw series=cb:BTC-USD route=override reason=confidence_high",
    "QUANT_DEFER: question=7001 reason=m3_comparator_mismatch",
    "GOV_SUMMARY: tiers=FLOOR=1,LEAN=3 floor_used=1 exhausted=false remaining=83.12 allowance=0.1100 expected_llm_questions=600",
    "Run completed with 2 alertable degradation event(s) (bot=2, personal_key_fallback=0 of which donated_404=0, credit=0); "
    "exiting non-zero so CI marks this run red.",
    "SHADOW_ARM: question=1001 post=11001 arm=critic_b status=saved reason=converged est=0.1200",
    "SHADOW_ARM: question=1001 post=11001 arm=mc_logpool status=skipped reason=qtype est=0.0000",
    "MODEL_PROBE: model=anthropic/claude-haiku-5.5 status=not_served",
    "MODEL_PROBE_FALLBACK: model=anthropic/claude-haiku-5.5 fallback=openai/gpt-6-luna",
    "NUMERIC_REPAIR: question=2001 actions=platform_floor,single_projection",
    "ANCHOR_CHECK: question=2001 status=refetch_failed_TimeoutError",
    "US_GOV_SOURCE: question=2001 provider=federal_register status=ok reason=executive_order",
]
DROPPED = [
    # QA7 n1: floor lines that name a question stay in the private log
    "FLOOR_FORECAST: question=1001 reason=pipeline_error:KeyError",
    "FLOOR_FORECAST_LLM_FAILED: question=1001 error=TimeoutError",
    "TIER: question=1001 tier=FLOOR est=0.0010 allowance=0.1312 reason=credit",
    "STACKING base combine: binary mean of [0.61, 0.7] = 0.655",
    "THIN_PUBLISH_FLOOR: question=1001 raw=0.0300 clamped=0.0500 survivors=1",
    "FORECASTERS_SURVIVED: question=1001 survived=2/2 models=sol,terra",
    "Found Research for URL https://www.metaculus.com/questions/1/:\nThe rate is likely to rise",
    "NUMERIC_AGGREGATE: question=2001 qtype=numeric cdf_size=201 oor_low=0.020000 oor_high=0.020000",
    # planted: a value smuggled into an otherwise allowed marker must not pass
    "TIER: question=1001 tier=LEAN est=0.1100 allowance=0.1312 reason=p=0.73",
    "PUBLISH_STATUS: post=11001 question=1001 forecast=0.73 comment=ok",
    "QUANT_DEFER: question=7001 reason=probability 0.73 too high",
    # edges-1 planted: a shadow arm's value in any field of its marker must not pass
    "SHADOW_ARM: question=1001 post=11001 arm=critic_b status=saved reason=p=0.73 est=0.1200",
    "SHADOW_ARM: question=1001 post=11001 arm=critic_b status=saved reason=converged est=0.73",
    "SHADOW_ARM: question=1001 post=11001 arm=critic_b status=saved reason=converged est=0.1200 forecast=0.73",
    "SHADOW_ARM: question=1001 post=11001 arm=mystery status=saved reason=ok est=0.0000",
    # edges-2 planted: a repair marker may carry step names only, never a level or a stretch factor
    "NUMERIC_REPAIR: question=2001 actions=stretch=1.43",
    "NUMERIC_REPAIR: question=2001 actions=platform_floor oor_high=0.05",
    "ANCHOR_CHECK: question=2001 status=stale newest=2026-09-01",
    "US_GOV_SOURCE: question=2001 provider=congress_gov status=ok reason=4.4%",
]


def test_filter_keeps_only_value_free_markers() -> None:
    f = _load_filter()
    out = list(f.safe_lines(PREFIX + line for line in KEPT + DROPPED))
    assert out == KEPT


# ------------------------------------------------------------------------------ end to end


async def test_a_full_quant_publish_leaves_no_value_in_the_filtered_log(wire, caplog: pytest.LogCaptureFixture) -> None:
    f = _load_filter()
    caplog.set_level(logging.DEBUG)
    bot = _bot({"cb": QuantMode.OVERRIDE}, FakeHttp())
    await bot._run_individual_question(_btc_binary(7101))
    posted = wire.forecasts[0][0]["probability_yes"]
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    full_log = [formatter.format(r) for r in caplog.records]
    public = "\n".join(f.safe_lines(full_log))
    assert "PUBLISH_STATUS: post=107101 question=7101 forecast=ok comment=ok" in public
    for rendering in (f"{posted:.2f}", f"{posted:.3f}", f"{posted:.4f}", f"{posted * 100:.1f}%", repr(posted)):
        assert rendering not in public, f"the posted value leaked as {rendering!r}"
    # and the unfiltered log does carry forecast detail, so the filter is doing real work
    assert any("Model: quant" in line or "quant" in line for line in full_log)
