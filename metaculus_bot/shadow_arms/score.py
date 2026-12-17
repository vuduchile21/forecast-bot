"""``score-shadow``: paired comparison of each shadow arm against production on resolved questions (edges-1 item 5).

Usage (free; local files only):
    make score_shadow RESOLVED=resolved.json CACHE=.forecast_cache OUT=shadow_report.md
    uv run python -m metaculus_bot.shadow_arms.score --resolved resolved.json --cache-dir .forecast_cache --out r.md

``resolved.json`` is a list of resolved questions:
    {"post_id": 123, "resolution": true}                          binary (true/false or "yes"/"no")
    {"post_id": 124, "resolution": "Option B"}                    multiple choice (the winning option's name)
    {"post_id": 125, "resolution": 41.7}                          numeric/discrete/date (the resolved value)
optionally with ``"our_forecast"`` (the same JSON shape a record's ``baseline`` has) to score against the forecast
actually posted instead of the record's pre-validation member mean. Annulled questions are simply left out.

For every arm, each resolved question it saved a record for gives one paired difference
    d = (arm score - production score) x baseline_to_peer_factor     [spot-peer points per question]
using ``scoring_common``'s Metaculus log scores. The report gives n, the mean difference, a 95% bootstrap CI
(questions resampled, 10,000 draws, fixed seed) and the switch-rule verdict from 14_edge_plan_locked.md: switch
only if the mean is >= 0 and the CI's lower bound is > -1 pt/q on >= 40 resolved questions.

Questions are only ever scored after they resolve, so the report carries no forecast for an open question.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from metaculus_bot.bootstrap import bootstrap_means
from metaculus_bot.scoring_common import baseline_to_peer_factor, binary_log_score, mc_log_score, numeric_log_score
from metaculus_bot.shadow_arms.core import SHADOW_DIRNAME, load_arm_records

SWITCH_MIN_N = 40
SWITCH_CI_LOWER = -1.0
N_BOOTSTRAP = 10_000
SEED = 20261216


@dataclass(frozen=True)
class ArmScore:
    arm: str
    n: int
    mean: float
    ci_low: float
    ci_high: float
    verdict: str
    by_type: dict[str, int]


def _binary_outcome(resolution: Any) -> bool | None:
    if isinstance(resolution, bool):
        return resolution
    if isinstance(resolution, str) and resolution.strip().lower() in ("yes", "no", "true", "false"):
        return resolution.strip().lower() in ("yes", "true")
    return None


def score_forecast(record: dict[str, Any], forecast: dict[str, Any], resolution: Any) -> float | None:
    """Metaculus log score of one forecast (binary/MC log-base-K x100, numeric 50 ln), or None when unscorable."""
    kind = record.get("type")
    if kind == "binary":
        outcome = _binary_outcome(resolution)
        return None if outcome is None else binary_log_score(float(forecast["p"]), outcome)
    if kind == "multiple_choice":
        options = list(record.get("options") or forecast["options"])
        if resolution not in options:
            return None
        return mc_log_score([float(forecast["options"].get(o, 0.0)) for o in options], options.index(resolution))
    if kind == "numeric":
        try:
            value = float(resolution)
        except (TypeError, ValueError):
            return None
        return numeric_log_score(
            [float(x) for x in forecast["cdf"]],
            value,
            float(record["lower_bound"]),
            float(record["upper_bound"]),
            open_lower_bound=bool(record["open_lower_bound"]),
            open_upper_bound=bool(record["open_upper_bound"]),
            zero_point=record.get("zero_point"),
        )
    return None


def _peer_factor(record: dict[str, Any]) -> float:
    kind = record["type"]
    if kind == "multiple_choice":
        return baseline_to_peer_factor(kind, n_options=len(record.get("options") or []))
    return baseline_to_peer_factor("numeric" if kind == "numeric" else kind)


def paired_differences(
    records: dict[int, dict[str, Any]], resolved: dict[int, dict[str, Any]]
) -> tuple[list[float], dict[str, int]]:
    diffs: list[float] = []
    by_type: dict[str, int] = {}
    for post_id, rec in sorted(records.items()):
        res = resolved.get(post_id)
        if res is None or "resolution" not in res:
            continue
        baseline = res.get("our_forecast") or rec.get("baseline")
        if not baseline or not rec.get("forecast"):
            continue
        arm_score = score_forecast(rec, rec["forecast"], res["resolution"])
        base_score = score_forecast(rec, baseline, res["resolution"])
        if arm_score is None or base_score is None or not (math.isfinite(arm_score) and math.isfinite(base_score)):
            continue
        diffs.append((arm_score - base_score) * _peer_factor(rec))
        by_type[rec["type"]] = by_type.get(rec["type"], 0) + 1
    return diffs, by_type


def verdict(n: int, mean: float, ci_low: float) -> str:
    if n < SWITCH_MIN_N:
        return f"KEEP SHADOW (n={n} < {SWITCH_MIN_N} resolved)"
    if mean >= 0.0 and ci_low > SWITCH_CI_LOWER:
        return "SWITCH-ELIGIBLE (mean >= 0 and CI lower bound > -1 pt/q)"
    return "KEEP SHADOW (switch rule not met)"


def score_arm(arm: str, records: dict[int, dict[str, Any]], resolved: dict[int, dict[str, Any]]) -> ArmScore:
    diffs, by_type = paired_differences(records, resolved)
    if not diffs:
        return ArmScore(arm, 0, float("nan"), float("nan"), float("nan"), verdict(0, 0.0, 0.0), by_type)
    mean = float(np.mean(diffs))
    if len(diffs) == 1:
        lo = hi = mean
    else:
        boots = bootstrap_means(diffs, n_bootstrap=N_BOOTSTRAP, seed=SEED)
        lo, hi = (float(x) for x in np.percentile(boots, [2.5, 97.5]))
    return ArmScore(arm, len(diffs), mean, lo, hi, verdict(len(diffs), mean, lo), by_type)


def render(scores: Sequence[ArmScore]) -> str:
    lines = [
        "# Shadow arms: paired comparison against production",
        "",
        "Difference = arm minus production, in spot-peer points per resolved question (positive favours the arm). "
        f"95% bootstrap CI over questions ({N_BOOTSTRAP} draws). Switch rule: n >= {SWITCH_MIN_N}, mean >= 0, "
        f"CI lower > {SWITCH_CI_LOWER}.",
        "",
        "| Arm | n | Mean diff | 95% CI | Types | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for s in scores:
        types = ", ".join(f"{k} {v}" for k, v in sorted(s.by_type.items())) or "-"
        if s.n:
            lines.append(
                f"| {s.arm} | {s.n} | {s.mean:+.2f} | [{s.ci_low:+.2f}, {s.ci_high:+.2f}] | {types} | {s.verdict} |"
            )
        else:
            lines.append(f"| {s.arm} | 0 | - | - | - | {s.verdict} |")
    return "\n".join(lines) + "\n"


def load_resolved(path: Path) -> dict[int, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("questions", data) if isinstance(data, dict) else data
    return {int(r["post_id"]): r for r in rows if isinstance(r, dict) and "post_id" in r}


def run(resolved_path: Path, cache_dir: Path, out: Path | None) -> list[ArmScore]:
    resolved = load_resolved(resolved_path)
    arms = load_arm_records(cache_dir / SHADOW_DIRNAME)
    scores = [score_arm(arm, recs, resolved) for arm, recs in sorted(arms.items())]
    text = render(scores)
    if out is not None:
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(
            json.dumps([s.__dict__ for s in scores], indent=2, default=str), encoding="utf-8"
        )
    return scores


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="score-shadow", description="Paired comparison of shadow arms vs production.")
    parser.add_argument("--resolved", type=Path, required=True, help="JSON list of resolved questions")
    parser.add_argument("--cache-dir", type=Path, default=Path(".forecast_cache"), help="decrypted forecast cache")
    parser.add_argument("--out", type=Path, default=None, help="write the markdown report here (and .json beside it)")
    args = parser.parse_args(argv)
    scores = run(args.resolved, args.cache_dir, args.out)
    sys.stdout.write(render(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
