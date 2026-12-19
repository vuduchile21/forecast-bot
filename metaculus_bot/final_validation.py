"""M1: the last check on the aggregated forecast, at the publish seam (03a 4.2(1)).

``validate_and_repair(report)`` runs inside the publish wrapper after the close gate and before any
POST, on every path (LLM ensemble, quant, floor). It never raises: a forecast it cannot repair is
replaced by the deterministic prior (a raise here would forfeit the question).

- binary: finite, then the single clip to [0.02, 0.98] (chair decision 4; nostream's 0.01 is not used)
- multiple choice: option names exactly the question's, each >= 0.01, renormalised
- numeric / discrete / date: length == cdf_size, the server's step/bound rules
  (``numeric.pmf_cdf.validate_grid_cdf``, the production replica), no NaN, the declared median
  inside [lower - range, upper + range], and the M3 scale check when M3 ran. Shape violations
  are repaired with the quant core's legalizer; a units/scale problem is not repairable and
  falls to the prior.

Log lines carry the question id, the status and the rule that fired, never a forecast value
(chair decision 3; tests/test_no_forecast_values_in_logs.py enforces it).
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from forecasting_tools import (
    BinaryQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.questions import DateQuestion, NumericQuestion

from metaculus_bot.constants import PUBLISH_BINARY_MAX, PUBLISH_BINARY_MIN, PUBLISH_MC_MIN
from metaculus_bot.floor_prior import floor_prior_enabled, prior_value
from metaculus_bot.numeric.date_axis import numeric_view
from metaculus_bot.numeric.grid_distribution import distribution_from_grid_cdf
from metaculus_bot.numeric.pmf_cdf import validate_grid_cdf
from metaculus_bot.quant.core import legalize_cdf

logger = logging.getLogger(__name__)

Status = Literal["ok", "clipped", "repaired", "floored", "unrepairable"]


@dataclass(frozen=True)
class RepairResult:
    status: Status
    reasons: tuple[str, ...] = ()


# qid -> extra numeric check (the M3 scale/closed-bound check), registered by the forecaster.
NumericCheck = Callable[[float], list[str]]
_NUMERIC_CHECKS: dict[int, NumericCheck] = {}
_COUNTS_LOCK = threading.Lock()
_COUNTS: dict[str, int] = {"clipped": 0, "repaired": 0, "floored": 0, "unrepairable": 0}


def register_numeric_check(qid: int, check: NumericCheck) -> None:
    _NUMERIC_CHECKS[qid] = check


def final_validation_counts() -> dict[str, int]:
    return dict(_COUNTS)


def reset_final_validation_counts() -> None:
    with _COUNTS_LOCK:
        for key in _COUNTS:
            _COUNTS[key] = 0


def _bump(key: str) -> None:
    with _COUNTS_LOCK:
        _COUNTS[key] += 1


def validate_and_repair(report: Any) -> RepairResult:
    """Validate ``report.prediction`` against ``report.question``; repair or floor in place."""
    question: MetaculusQuestion | None = getattr(report, "question", None)
    if question is None:
        return RepairResult("ok", ("no_question",))
    qid = question.id_of_question
    try:
        result = _validate(report, question)
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: the validator must never forfeit a question
        result = _floor(report, question, f"validator_error:{type(exc).__name__}")
    if result.status != "ok":
        _bump(result.status)
        logger.warning(
            "FINAL_VALIDATION: question=%s post=%s status=%s rules=%s",
            qid,
            question.id_of_post,
            result.status,
            ",".join(result.reasons),
        )
    return result


def final_validation_note(result: RepairResult) -> str:
    """The comment addendum for a forecast the validator changed (QA1-04). Carries no forecast value."""
    rules = ", ".join(result.reasons) or "unspecified"
    if result.status == "clipped":
        what = (
            f"the forecast described above lies outside the posting range [{PUBLISH_BINARY_MIN:.0%}, "
            f"{PUBLISH_BINARY_MAX:.0%}] and was clipped to the nearest bound before posting"
        )
    elif result.status == "floored":
        what = (
            "the forecast described above failed the final publish checks and was REPLACED by a fixed, "
            "uninformed prior before posting"
        )
    else:
        what = "the forecast described above was mechanically repaired to meet the platform's rules before posting"
    return f"## Final validation\n\nNote: {what} (rule: {rules}). The posted forecast is that value."


def _validate(report: Any, question: MetaculusQuestion) -> RepairResult:
    if isinstance(question, BinaryQuestion):
        return _validate_binary(report, question)
    if isinstance(question, MultipleChoiceQuestion):
        return _validate_mc(report, question)
    if isinstance(question, (NumericQuestion, DateQuestion)):
        return _validate_numeric(report, question)
    return RepairResult("ok", ("unsupported_type",))


def _floor(report: Any, question: MetaculusQuestion, reason: str) -> RepairResult:
    if not floor_prior_enabled():
        return RepairResult("unrepairable", (reason, "prior_disabled"))
    report.prediction = prior_value(question)
    return RepairResult("floored", (reason,))


def _validate_binary(report: Any, question: BinaryQuestion) -> RepairResult:
    value = report.prediction
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return _floor(report, question, "binary_not_finite")
    clipped = min(PUBLISH_BINARY_MAX, max(PUBLISH_BINARY_MIN, float(value)))
    report.prediction = clipped
    if float(value) < 0.0 or float(value) > 1.0:
        return RepairResult("repaired", ("binary_out_of_unit_interval",))
    if clipped != float(value):
        # QA1-04 residual: ordinary clipping changes the posted value too, so the comment must say so.
        return RepairResult("clipped", ("binary_clipped_to_publish_range",))
    return RepairResult("ok")


def _validate_mc(report: Any, question: MultipleChoiceQuestion) -> RepairResult:
    pred = report.prediction
    options = getattr(pred, "predicted_options", None)
    if not options:
        return _floor(report, question, "mc_empty")
    by_name = {o.option_name: o.probability for o in options}
    if set(by_name) != set(question.options) or len(options) != len(question.options):
        return _floor(report, question, "mc_option_mismatch")
    raw = np.array([float(by_name[name]) for name in question.options])
    if not np.all(np.isfinite(raw)) or raw.sum() <= 0:
        return _floor(report, question, "mc_not_finite")
    probs = np.maximum(raw / raw.sum(), PUBLISH_MC_MIN)
    probs = probs / probs.sum()
    changed = bool(np.max(np.abs(probs - raw)) > 1e-9)
    report.prediction = PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=name, probability=float(p))
            for name, p in zip(question.options, probs, strict=True)
        ]
    )
    return RepairResult("repaired", ("mc_renormalised",)) if changed else RepairResult("ok")


def _validate_numeric(report: Any, question: NumericQuestion | DateQuestion) -> RepairResult:
    view = numeric_view(question)
    pred: NumericDistribution = report.prediction
    size = int(view.cdf_size)
    open_lower, open_upper = bool(view.open_lower_bound), bool(view.open_upper_bound)
    try:
        cdf = [float(p.percentile) for p in pred.get_cdf()]
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: an unbuildable CDF floors, never raises
        return _floor(report, question, f"cdf_unbuildable:{type(exc).__name__}")
    if len(cdf) != size:
        return _floor(report, question, "cdf_size_mismatch")
    if not all(math.isfinite(v) for v in cdf):
        return _floor(report, question, "cdf_not_finite")

    reasons: list[str] = []
    lower, upper = float(view.lower_bound), float(view.upper_bound)
    span = upper - lower
    declared = getattr(pred, "declared_percentiles", None) or []
    median = next((float(p.value) for p in declared if abs(float(p.percentile) - 0.5) < 1e-9), None)
    if median is not None and not (lower - span <= median <= upper + span):
        return _floor(report, question, "median_off_range_units")
    check = _NUMERIC_CHECKS.get(question.id_of_question or -1)
    if check is not None and median is not None:
        problems = check(median)
        if any("units/scale" in p for p in problems):
            return _floor(report, question, "m3_scale_mismatch")

    try:
        validate_grid_cdf(cdf, cdf_size=size, open_lower=open_lower, open_upper=open_upper)
        return RepairResult("ok")
    except RuntimeError:
        reasons.append("cdf_server_rules")
    try:
        repaired = legalize_cdf(np.asarray(cdf), open_lower=open_lower, open_upper=open_upper, tail_floor=0.0)
        validate_grid_cdf(repaired, cdf_size=size, open_lower=open_lower, open_upper=open_upper)
    except (RuntimeError, ValueError):
        return _floor(report, question, "cdf_unrepairable")
    report.prediction = distribution_from_grid_cdf(view, repaired)
    return RepairResult("repaired", tuple(reasons))
