"""Replay the seasonal numeric floors on resolved seasonal questions (edges-2 validation, free, offline).

17_seasonal_plan_locked "Validation": replay the width and tail floors on the seasonal numeric questions
with the bot-CP median as the location; ship if the mean log-score gain vs no floor is >= 0 with its 95%
bootstrap CI lower bound > -0.02 nats/q; run once on fall with a summer fit and once the other way.

Per question, on the 201-point grid in displayed-range units:

* the NO-FLOOR forecast is a base distribution (logistic, or Student-t with 3 df at the same IQR) at the
  CP median, truncated and renormalized on closed sides, with the production 2% platform floor applied
  (every Metaculus publish already gets it);
* the FLOOR forecast is that same CDF passed through ``apply_seasonal_floors`` (the production code);
* the score is the log of the mass the forecast put on the outcome's bin (or beyond the open bound it
  escaped); the Metaculus baseline term cancels in the paired difference.

The base scale is a sweep, because what the floor is worth depends on how narrow the unfloored forecast is;
0.075 x width (MiniBench's fitted width, the narrowest a member set plausibly publishes) is the primary arm.

Usage: uv run python scripts/seasonal_floor_replay.py /path/to/seasonal [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from metaculus_bot.numeric.cdf_repair import LOGISTIC_IQR_PER_SCALE, legalize
from metaculus_bot.numeric.out_of_range_floor import floor_out_of_range_tails
from metaculus_bot.numeric.seasonal_floor import SeasonalFloorParams, apply_seasonal_floors, is_growing_count
from metaculus_bot.numeric.tail_consistency import repair_tail_consistency

GRID = 201
PLATFORM_FLOOR = 0.02
SHIP_CI_LOWER = -0.02
BOOTSTRAP_DRAWS = 10_000
BASE_SCALES = (0.05, 0.075, 0.10, 0.15)
PRIMARY_BASE = ("logistic", 0.075)
_T_DF = 3
_T_Q75 = float(student_t.ppf(0.75, _T_DF))


@dataclass(frozen=True)
class Row:
    season: str
    qid: str
    title: str
    open_lower: bool
    open_upper: bool
    u_cp: float
    u_out: float
    oob: str  # "", "low", "high"


def _bool(s: str) -> bool | None:
    return {"true": True, "false": False}.get(s.strip().lower())


def load_summer(root: Path) -> list[Row]:
    rows = []
    with open(root / "summer" / "numeric_pit.csv", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))
    for r in records:
        olo, ohi = _bool(r["olo"]), _bool(r["ohi"])
        if olo is None or ohi is None or not r["u_cp"] or not r["u_out"]:
            continue
        oob = {"in": ""}.get(r["oob"], r["oob"])
        rows.append(Row("summer", r["id"], r["title"], olo, ohi, float(r["u_cp"]), float(r["u_out"]), oob))
    return rows


def load_fall(root: Path) -> list[Row]:
    rows = []
    with open(root / "fall" / "fall_resolved.csv", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))
    for r in records:
        if r["type"] not in ("numeric", "discrete"):
            continue
        olo, ohi = _bool(r["open_lower"]), _bool(r["open_upper"])
        if olo is None or ohi is None or not r["u_cp"] or not r["u"]:
            continue
        rows.append(Row("fall", r["id"], r["title"], olo, ohi, float(r["u_cp"]), float(r["u"]), r["outside"]))
    return rows


_BASE: dict[tuple[object, ...], np.ndarray] = {}


def base_cdf(row: Row, kind: str, scale: float) -> np.ndarray:
    key = (row.season, row.qid, kind, scale)
    if key not in _BASE:
        _BASE[key] = _base_cdf(row, kind, scale)
    return _BASE[key]


def _base_cdf(row: Row, kind: str, scale: float) -> np.ndarray:
    x = np.linspace(0.0, 1.0, GRID)
    m = min(max(row.u_cp, 0.0), 1.0)
    if kind == "logistic":
        cdf = 1.0 / (1.0 + np.exp(-(x - m) / scale))
    else:  # Student-t, 3 df, with the logistic's IQR
        t_scale = scale * LOGISTIC_IQR_PER_SCALE / (2.0 * _T_Q75)
        cdf = student_t.cdf((x - m) / t_scale, _T_DF)
    lo = 0.0 if row.open_lower else float(cdf[0])
    hi = 1.0 if row.open_upper else float(cdf[-1])
    cdf = (cdf - lo) / (hi - lo)
    cdf = legalize(cdf, open_lower=row.open_lower, open_upper=row.open_upper)
    return floor_out_of_range_tails(cdf, open_lower=row.open_lower, open_upper=row.open_upper, floor=PLATFORM_FLOOR).cdf


def log_score(cdf: np.ndarray, row: Row) -> float:
    """Log of the mass on the outcome's bin; an escape past a CLOSED bound scores its edge bin."""
    if row.oob == "high" and row.open_upper:
        mass = 1.0 - float(cdf[-1])
    elif row.oob == "low" and row.open_lower:
        mass = float(cdf[0])
    else:
        u = min(max(row.u_out, 0.0), 1.0)
        j = min(int(u * (GRID - 1)), GRID - 2)
        mass = float(cdf[j + 1] - cdf[j])
    return math.log(max(mass, 1e-12))


_CACHE: dict[tuple[object, ...], np.ndarray] = {}


def _stretched(row: Row, kind: str, scale: float, params: SeasonalFloorParams) -> np.ndarray:
    """The base CDF after the spread step alone (cached: it depends on the spread floor, not the tails)."""
    key = (row.season, row.qid, kind, scale, params.spread, params.k_max)
    if key not in _CACHE:
        spread_only = replace(params, lower_tail=0.0, upper_tail=0.0, single_open_tail=0.0, growing_upper_tail=0.0)
        _CACHE[key], _ = apply_seasonal_floors(
            base_cdf(row, kind, scale),
            open_lower=row.open_lower,
            open_upper=row.open_upper,
            growing=False,
            params=spread_only,
        )
    return _CACHE[key]


def gains(rows: list[Row], params: SeasonalFloorParams, kind: str, scale: float) -> np.ndarray:
    """Per-question log-score gain of the floored forecast over the unfloored one.

    Equivalent to one ``apply_seasonal_floors`` call with ``params``: the spread step runs first there too,
    and with the spread already met the second call's spread step is a no-op.
    """
    tails_only = replace(params, spread=0.0)
    out = []
    for row in rows:
        cdf = base_cdf(row, kind, scale)
        floored, _ = apply_seasonal_floors(
            _stretched(row, kind, scale, params),
            open_lower=row.open_lower,
            open_upper=row.open_upper,
            growing=is_growing_count(row.title),
            params=tails_only,
        )
        out.append(log_score(floored, row) - log_score(cdf, row))
    return np.asarray(out)


def consistency_gains(rows: list[Row], params: SeasonalFloorParams, kind: str, scale: float) -> tuple[np.ndarray, int]:
    """Gain of adding the tail-consistency repair (then re-flooring, as publish_repairs does) over the floors alone."""
    out, fired = [], 0
    tails_only = replace(params, spread=0.0)
    for row in rows:
        growing = is_growing_count(row.title)
        floored, _ = apply_seasonal_floors(
            base_cdf(row, kind, scale),
            open_lower=row.open_lower,
            open_upper=row.open_upper,
            growing=growing,
            params=params,
        )
        mixed, _, actions = repair_tail_consistency(floored, open_lower=row.open_lower, open_upper=row.open_upper)
        repaired = floored
        if actions:
            fired += 1
            refloored = floor_out_of_range_tails(
                mixed, open_lower=row.open_lower, open_upper=row.open_upper, floor=PLATFORM_FLOOR
            ).cdf
            repaired, _ = apply_seasonal_floors(
                refloored, open_lower=row.open_lower, open_upper=row.open_upper, growing=growing, params=tails_only
            )
            repaired = legalize(repaired, open_lower=row.open_lower, open_upper=row.open_upper)
        out.append(log_score(repaired, row) - log_score(floored, row))
    return np.asarray(out), fired


def bootstrap_ci(values: np.ndarray, seed: int = 20261217) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(BOOTSTRAP_DRAWS, values.size))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(values: np.ndarray) -> dict[str, float]:
    lo, hi = bootstrap_ci(values)
    mean = float(values.mean())
    return {"n": int(values.size), "mean": mean, "ci_lo": lo, "ci_hi": hi, "passes": mean >= 0 and lo > SHIP_CI_LOWER}


def param_grid() -> list[SeasonalFloorParams]:
    grid = []
    for spread, total, upper_share, growing in itertools.product(
        (0.08, 0.10, 0.12, 0.14, 0.16), (0.04, 0.06, 0.08, 0.10, 0.12), (0.5, 0.625, 0.75), (0.10, 0.15, 0.20)
    ):
        grid.append(
            SeasonalFloorParams(
                spread=spread,
                lower_tail=total * (1 - upper_share),
                upper_tail=total * upper_share,
                single_open_tail=total,
                growing_upper_tail=max(growing, total * upper_share),
            )
        )
    return grid


def fit(rows: list[Row], kind: str, scale: float, objective: str = "ci_lo") -> SeasonalFloorParams:
    """The grid point that maximizes ``objective`` on ``rows``: the bootstrap CI lower bound (the quantity the
    ship rule is about, so the fit prefers a floor that reliably does not hurt) or the plain mean."""
    return max(param_grid(), key=lambda p: summarize(gains(rows, p, kind, scale))[objective])


def _print_row(label: str, s: dict[str, float], digits: int = 3) -> None:
    print(
        f"{label} gain={s['mean']:+.{digits}f} [{s['ci_lo']:+.{digits}f}, {s['ci_hi']:+.{digits}f}] "
        f"{'PASS' if s['passes'] else 'FAIL'}"
    )


def _defaults_section(seasons: dict[str, list[Row]], arms: list[tuple[str, float]], report: dict[str, object]) -> None:
    defaults = SeasonalFloorParams()
    plan = SeasonalFloorParams(
        spread=0.12, lower_tail=0.03, upper_tail=0.05, single_open_tail=0.08, growing_upper_tail=0.15
    )
    for season, rows in seasons.items():
        s = summarize(gains(rows, plan, *PRIMARY_BASE))
        report[f"plan_levels:{season}"] = s
        _print_row(f"PLAN_LEVELS base={PRIMARY_BASE[0]}:{PRIMARY_BASE[1]} {season:<6}", s)
    for kind, scale in arms:
        for season, rows in seasons.items():
            s = summarize(gains(rows, defaults, kind, scale))
            report[f"defaults:{kind}:{scale}:{season}"] = s
            _print_row(f"DEFAULTS base={kind}:{scale:<5} {season:<6} n={s['n']:3d}", s)


def _cross_section(seasons: dict[str, list[Row]], arms: list[tuple[str, float]], report: dict[str, object]) -> None:
    for (kind, scale), objective in itertools.product(arms, ("ci_lo", "mean")):
        for fit_on, test_on in (("summer", "fall"), ("fall", "summer")):
            fitted = fit(seasons[fit_on], kind, scale, objective)
            s = summarize(gains(seasons[test_on], fitted, kind, scale))
            report[f"cross:{kind}:{scale}:{objective}:{fit_on}->{test_on}"] = {**s, "params": asdict(fitted)}
            _print_row(
                f"CROSS base={kind}:{scale:<5} obj={objective:<5} fit={fit_on:<6} test={test_on:<6} "
                f"fit spread={fitted.spread} tails={fitted.lower_tail:.3f}/{fitted.upper_tail:.3f} "
                f"single={fitted.single_open_tail} growing={fitted.growing_upper_tail}",
                s,
            )


def _pooled_section(seasons: dict[str, list[Row]], report: dict[str, object]) -> None:
    # Informational: the same robust objective refit on both seasons pooled. NOT what ships: the shipped set is the
    # one that maximizes the WORSE season's lower bound, which is also the summer fit validated on fall above.
    kind, scale = PRIMARY_BASE
    pooled = seasons["summer"] + seasons["fall"]
    refit = fit(pooled, kind, scale, "ci_lo")
    report["pooled_refit_not_shipped"] = asdict(refit)
    print(f"POOLED_REFIT (not shipped) base={kind}:{scale} {asdict(refit)}")
    for season, rows in {**seasons, "pooled": pooled}.items():
        s = summarize(gains(rows, refit, kind, scale))
        report[f"pooled_refit_in_sample:{season}"] = s
        _print_row(f"POOLED_REFIT {season:<6} (in-sample)", s)


def _consistency_section(
    seasons: dict[str, list[Row]], arms: list[tuple[str, float]], report: dict[str, object]
) -> None:
    # Item 4: the tail-consistency repair on top of the shipped floors, every base arm.
    for kind, scale in arms:
        for season, rows in seasons.items():
            values, fired = consistency_gains(rows, SeasonalFloorParams(), kind, scale)
            s = summarize(values)
            report[f"tail_consistency:{kind}:{scale}:{season}"] = {**s, "fired": fired}
            _print_row(f"CONSISTENCY base={kind}:{scale:<5} {season:<6} fired={fired:3d}/{len(rows)}", s, digits=4)


def _ablation_section(seasons: dict[str, list[Row]], report: dict[str, object]) -> None:
    defaults = SeasonalFloorParams()
    ablations = {
        "spread_only": replace(defaults, lower_tail=0, upper_tail=0, single_open_tail=0, growing_upper_tail=0),
        "tails_only": replace(defaults, spread=0.0),
        "no_growing": replace(defaults, growing_upper_tail=0.0),
    }
    for name, p in ablations.items():
        for season, rows in seasons.items():
            s = summarize(gains(rows, p, *PRIMARY_BASE))
            report[f"ablation:{name}:{season}"] = s
            _print_row(f"ABLATION {name:<12} {season:<6}", s)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("seasonal_dir", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    seasons = {"summer": load_summer(args.seasonal_dir), "fall": load_fall(args.seasonal_dir)}
    report: dict[str, object] = {"n": {k: len(v) for k, v in seasons.items()}}
    print(f"questions: summer {len(seasons['summer'])}, fall {len(seasons['fall'])}")
    print(f"shipped params (numeric/config.py): {asdict(SeasonalFloorParams())}")
    arms = [("logistic", s) for s in BASE_SCALES] + [("student_t3", s) for s in BASE_SCALES]
    _defaults_section(seasons, arms, report)
    _cross_section(seasons, arms, report)
    _pooled_section(seasons, report)
    _consistency_section(seasons, arms, report)
    _ablation_section(seasons, report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
