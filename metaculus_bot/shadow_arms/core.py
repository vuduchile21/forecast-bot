"""Shadow arms: configuration, sampling, private storage, spend ledger, and value plumbing (edges-1 item 5).

A shadow arm is an alternative configuration (a different roster, a critic loop, a different pooling rule) that
runs on a sampled fraction of questions beside the production forecast. It computes its own forecast, saves it to
the private forecast cache (``$FORECAST_CACHE_DIR/shadow_arms/<arm>/<post_id>.json``, inside the AES-encrypted
blob the forecast loop persists; chair decisions 3 and 18), and is scored after resolution by ``score-shadow``.

It NEVER posts and NEVER logs a forecast value (chair decision 3): every log line here carries ids, arm names,
statuses, reason codes and dollar estimates only, and only the ``SHADOW_ARM`` line shape below is allowlisted for
the public console. The plumbing is the quant SHADOW plumbing (``quant.shadow.save_shadow``), pointed at a
per-arm directory.

Repo variable (all arms off by default):
    SHADOW_ARMS = "critic_b:0.25:5,mc_logpool:1:0"    name:rate:budget_usd, comma separated
``rate`` is the sampled fraction of eligible questions (deterministic hash of arm and post id, so a re-run of the
same post makes the same choice); ``budget_usd`` caps the arm's estimated spend over the season (ledger in the
private cache). An arm with no LLM calls (mc_logpool) ignores the budget.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from forecasting_tools import BinaryQuestion, MetaculusQuestion, MultipleChoiceQuestion, NumericQuestion

from metaculus_bot.constants import FORECAST_CACHE_DIR_ENV, PUBLISH_BINARY_MAX, PUBLISH_BINARY_MIN
from metaculus_bot.probabilistic_tools.mc_pooling import pool_mc
from metaculus_bot.quant.shadow import save_shadow

logger = logging.getLogger(__name__)

SHADOW_ARMS_ENV = "SHADOW_ARMS"
SHADOW_DIRNAME = "shadow_arms"
LEDGER_NAME = "ledger.json"

# Estimated USD per question each arm adds (priors; E7 $/call table). mc_logpool makes no call.
ARM_EST_COST_USD: dict[str, float] = {
    "current_mix": 0.23,  # Sol high + Opus medium on our research (the pre-edges-1 FULL members)
    "upstream_parity": 0.76,  # Sol high + Opus high + Astra high (nostream's roster) on our research
    "critic_b": 0.12,  # Sol-medium critic with search (<= 2 rounds) + member revisions
    "mc_logpool": 0.0,
}
ARM_NAMES: tuple[str, ...] = tuple(ARM_EST_COST_USD)
# Which question types each arm can produce a forecast for.
ARM_QTYPES: dict[str, frozenset[str]] = {
    "current_mix": frozenset({"binary", "multiple_choice", "numeric"}),
    "upstream_parity": frozenset({"binary", "multiple_choice", "numeric"}),
    "critic_b": frozenset({"binary", "multiple_choice", "numeric"}),
    "mc_logpool": frozenset({"multiple_choice"}),
}


@dataclass(frozen=True)
class ArmConfig:
    name: str
    rate: float
    budget_usd: float

    @property
    def est_cost_usd(self) -> float:
        return ARM_EST_COST_USD[self.name]


def arms_from_env(raw: str | None = None) -> list[ArmConfig]:
    """Parse SHADOW_ARMS; unknown names and malformed entries are dropped with a warning. Empty -> no arms."""
    raw = os.getenv(SHADOW_ARMS_ENV, "") if raw is None else raw
    arms: list[ArmConfig] = []
    for entry in raw.split(","):
        spec = entry.strip()
        if not spec:
            continue
        fields = spec.split(":")
        name = fields[0].strip()
        if name not in ARM_EST_COST_USD:
            logger.warning("SHADOW_ARM_CONFIG: unknown arm=%s ignored", name)
            continue
        try:
            rate = float(fields[1]) if len(fields) > 1 and fields[1].strip() else 0.0
            budget = float(fields[2]) if len(fields) > 2 and fields[2].strip() else 0.0
        except ValueError:
            logger.warning("SHADOW_ARM_CONFIG: malformed entry for arm=%s ignored", name)
            continue
        if not (math.isfinite(rate) and math.isfinite(budget)):
            continue
        arms.append(ArmConfig(name=name, rate=min(1.0, max(0.0, rate)), budget_usd=max(0.0, budget)))
    return arms


def sampled(arm: str, post_id: int | None, rate: float) -> bool:
    """Deterministic per (arm, post): the same post always makes the same choice, independent across arms."""
    if post_id is None or rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.sha256(f"{arm}:{post_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < rate


def question_kind(question: MetaculusQuestion) -> str | None:
    if isinstance(question, BinaryQuestion):
        return "binary"
    if isinstance(question, MultipleChoiceQuestion):
        return "multiple_choice"
    if isinstance(question, NumericQuestion):  # numeric, discrete and date all carry a CDF
        return "numeric"
    return None


# ------------------------------------------------------------------------------------------- storage


def shadow_root(cache_dir: Path | None = None) -> Path | None:
    if cache_dir is not None:
        return cache_dir / SHADOW_DIRNAME
    raw = os.getenv(FORECAST_CACHE_DIR_ENV, "").strip()
    return Path(raw) / SHADOW_DIRNAME if raw else None


def save_arm_record(arm: str, post_id: int | None, record: dict[str, Any], *, root: Path | None = None) -> Path | None:
    """Quant SHADOW plumbing, per arm directory. Never logs the record."""
    base = root if root is not None else shadow_root()
    if base is None:
        return None
    return save_shadow(post_id, record, directory=base / arm)


def load_arm_records(root: Path) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = {}
    if not root.is_dir():
        return out
    for arm_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        records: dict[int, dict[str, Any]] = {}
        for path in sorted(arm_dir.glob("*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
                records[int(rec["post_id"])] = rec
            except (OSError, ValueError, KeyError, TypeError):
                continue
        out[arm_dir.name] = records
    return out


class SpendLedger:
    """Season spend per arm (estimated), kept in the private cache; no forecast content."""

    def __init__(self, root: Path | None) -> None:
        self.path = root / LEDGER_NAME if root is not None else None
        self.spent: dict[str, float] = {}
        if self.path is not None and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.spent = {str(k): float(v) for k, v in data.items()}
            except (OSError, ValueError, TypeError):
                self.spent = {}

    def can_spend(self, arm: ArmConfig) -> bool:
        if arm.est_cost_usd <= 0.0:
            return True
        return self.spent.get(arm.name, 0.0) + arm.est_cost_usd <= arm.budget_usd + 1e-9

    def add(self, arm: ArmConfig) -> None:
        if arm.est_cost_usd <= 0.0:
            return
        self.spent[arm.name] = round(self.spent.get(arm.name, 0.0) + arm.est_cost_usd, 6)
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.spent, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            logger.warning("SHADOW_ARM_LEDGER_WRITE_FAILED: error=%s", type(exc).__name__)


# ------------------------------------------------------------------------------------------- values


def serialize_value(kind: str, value: Any) -> dict[str, Any]:
    """A member/arm forecast as plain JSON: binary p, MC option->p, numeric CDF values."""
    if kind == "binary":
        return {"p": float(value)}
    if kind == "multiple_choice":
        return {"options": {o.option_name: float(o.probability) for o in value.predicted_options}}
    return {"cdf": [float(p.percentile) for p in value.get_cdf()]}


def question_meta(question: MetaculusQuestion, kind: str) -> dict[str, Any]:
    meta: dict[str, Any] = {"post_id": question.id_of_post, "question_id": question.id_of_question, "type": kind}
    if kind == "multiple_choice":
        meta["options"] = list(getattr(question, "options", []) or [])
    if kind == "numeric":
        meta.update(
            {
                "lower_bound": float(getattr(question, "lower_bound", 0.0)),
                "upper_bound": float(getattr(question, "upper_bound", 1.0)),
                "open_lower_bound": bool(getattr(question, "open_lower_bound", False)),
                "open_upper_bound": bool(getattr(question, "open_upper_bound", False)),
                "zero_point": getattr(question, "zero_point", None),
            }
        )
    return meta


def clip_binary(p: float) -> float:
    return min(PUBLISH_BINARY_MAX, max(PUBLISH_BINARY_MIN, p))


def mean_forecast(kind: str, values: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Production's aggregate (stacking is off in prod: the mean of members), binary clipped as published."""
    if not values:
        raise ValueError("no member values")
    if kind == "binary":
        return {"p": clip_binary(sum(v["p"] for v in values) / len(values))}
    if kind == "multiple_choice":
        names = list(values[0]["options"])
        mean = {n: sum(v["options"][n] for v in values) / len(values) for n in names}
        total = sum(mean.values()) or 1.0
        return {"options": {n: p / total for n, p in mean.items()}}
    n = min(len(v["cdf"]) for v in values)
    return {"cdf": [sum(v["cdf"][i] for v in values) / len(values) for i in range(n)]}


def logpool_mc(values: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Arm D: geometric (log) pooling of member MC vectors, renormalized (probabilistic_tools.pool_mc)."""
    return {"options": pool_mc([dict(v["options"]) for v in values])}


def _pmf_from_cdf(cdf: Sequence[float]) -> list[float]:
    pmf = [cdf[0], *(max(cdf[i] - cdf[i - 1], 0.0) for i in range(1, len(cdf))), 1.0 - cdf[-1]]
    return [max(p, 1e-6) for p in pmf]


def _kl(p: Sequence[float], q: Sequence[float]) -> float:
    ps, qs = sum(p), sum(q)
    return sum((a / ps) * math.log((a / ps) / (b / qs)) for a, b in zip(p, q, strict=True) if a > 0)


def disagreement(kind: str, values: Sequence[dict[str, Any]]) -> float:
    """Binary: the spread of member probabilities in points (max - min, x100). MC / numeric: the largest KL of a
    member from the members' mean, in nats."""
    if len(values) < 2:
        return 0.0
    if kind == "binary":
        ps = [v["p"] for v in values]
        return (max(ps) - min(ps)) * 100.0
    pool = mean_forecast(kind, values)
    if kind == "multiple_choice":
        names = list(pool["options"])
        q = [max(pool["options"][n], 1e-6) for n in names]
        return max(_kl([max(v["options"][n], 1e-6) for n in names], q) for v in values)
    q = _pmf_from_cdf(pool["cdf"])
    return max(_kl(_pmf_from_cdf(v["cdf"]), q) for v in values)


def now_iso() -> str:
    return datetime.now(UTC).isoformat()
