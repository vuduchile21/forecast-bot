"""Gate G2: replay the M2 quant module on resolved questions and score it against the bots' baseline.

For each resolved question (from ``pull_questions.py``):
  1. classify with the M2 rules (``classifier.py``); ``low`` confidence -> not a quant question
  2. fetch history through ``GuardedFetcher`` with cutoff = the question's open time
     (``LeakGuard`` drops or, with ``--strict-leak``, raises on any point at/after it)
  3. build the quant distribution (``models.py`` -> quant/core.py) and the posted object
  4. score quant and baselines with the platform log score; randomized PIT; 50/90% coverage

Baselines (chair decision 8): the Metac template bots' forecasts where the API exposes them,
else the recency-weighted community prediction at close. 03b's pass rule checks the mean
difference against every baseline that is retrievable, so both are scored when present.

Proxy baselines, for bot-tournament questions where the API exposes neither (their resolutions come
from scraped cards, see ``scraped.py``), one per question and labelled as a proxy in the report:
  * ``cp_median``: numeric/discrete with a scraped CP median: the quant distribution moved
    (additively) so that its median is the CP median, put on the grid as ``to_posted`` does. Same spread, CP's location, so the delta
    measures location skill only.
  * ``uniform``: everything else (binaries: P(yes) = 0.5; numeric: uniform over the buckets). Its
    log score is 0, so the delta is the quant score itself. A weak baseline.

Per class it writes n, the mean log-score difference with paired bootstrap 90% and 95% CIs,
PIT deciles, coverage, the G2a synthetic calibration run, and the verdict per the 03b pass rule
(the task brief's fallback rule is reported next to it). Output: ``out/g2_report.md`` and
``out/g2_results.json``.

Usage:
  python -m backtest.run_g2 --questions backtest/cache/questions.json --out backtest/out
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "backtest"

from ._core import core
from .classifier import Parse, classify
from .leakguard import LeakGuard
from .models import (
    MARKET_SOURCES,
    market_kwargs,
    filter_launches,
    Defer,
    build_forecast,
    cdf_size,
    count_dist,
    daily_counts,
    grid_zero_point,
    interval,
    to_posted,
)
from .net import Http, requests_transport
from .scoring import (
    OUTLIER_POINTS,
    PROXY_NOTE,
    bootstrap_ci,
    coverage_flags,
    decide,
    pit,
    pit_chi2_p,
    pit_deciles,
    points_to_nats,
    resolution_value,
    score,
)
from .sources import GuardedFetcher, geocode, parse_iso

logger = logging.getLogger("run_g2")

ModelOverride = Callable[[Any, Parse], Any]
TEMPLATE_PREFIX = "metac-"
CLASSES_WITHOUT_G2A = {"ipca"}  # monthly series: 500 pseudo-questions do not exist (03b G2a is for daily data)
BASELINES = ("template", "cp", "cp_median", "uniform")  # order of preference for the primary baseline


# =============================================================================================
# Per-question replay
# =============================================================================================


def _baselines(q: dict, template_prefix: str) -> dict[str, list]:
    """{'cp': [forecast], 'template': [forecast, ...]} as posted objects (P(yes) or CDF lists)."""
    out: dict[str, list] = {}
    size = None
    if q["type"] != "binary":
        sc = q.get("scaling") or {}
        size = len(sc.get("continuous_range") or []) or None
    cp = q.get("cp")
    if cp and not cp.get("after_close"):
        f = cp.get("p_yes") if q["type"] == "binary" else cp.get("forecast_values")
        if f is not None and (q["type"] == "binary" or size is None or len(f) == size):
            out["cp"] = [f]
    tm = []
    for b in q.get("bot_forecasts") or []:
        if not str(b.get("author_username") or "").startswith(template_prefix):
            continue
        f = b.get("p_yes") if q["type"] == "binary" else b.get("values")
        if f is not None and (q["type"] == "binary" or size is None or len(f) == size):
            tm.append(f)
    if tm:
        out["template"] = tm
    return out


def uniform_posted(q: dict) -> float | list[float]:
    """The flat forecast: P(yes)=0.5, or a CDF linear in the bucket index (5% in each open tail)."""
    if q["type"] == "binary":
        return 0.5
    n = cdf_size(q)
    a = 0.05 if q.get("open_lower_bound") else 0.0
    b = 0.95 if q.get("open_upper_bound") else 1.0
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def proxy_baseline(q: dict, dist) -> tuple[str, float | list[float]]:
    """(name, posted forecast) for a question with no CP and no template-bot forecast."""
    cpm = q.get("cp_median")
    if q["type"] != "binary" and cpm is not None and math.isfinite(float(cpm)):
        sc = q.get("scaling") or {}
        lo, hi = float(sc["range_min"]), float(sc["range_max"])
        shift = float(cpm) - float(dist.ppf(np.array([0.5]))[0])
        edges = core.build_value_grid(lo, hi, cdf_size(q), grid_zero_point(sc.get("zero_point"), lo))
        cdf = core.legalize_cdf(
            dist.cdf(np.asarray(edges, dtype=float) - shift),
            open_lower=bool(q.get("open_lower_bound")),
            open_upper=bool(q.get("open_upper_bound")),
            tail_floor=core.METACULUS_TAIL_FLOOR,
        )
        return "cp_median", [float(v) for v in cdf]
    return "uniform", uniform_posted(q)


def replay_question(
    q: dict,
    http: Http,
    *,
    strict: bool,
    sources: dict | None,
    model_override: ModelOverride | None,
    template_prefix: str,
    rng: np.random.Generator,
    geocoder,
) -> tuple[dict, Parse | None]:
    rec: dict[str, Any] = {
        k: q.get(k) for k in ("post_id", "question_id", "tournament", "title", "type", "open_time", "resolution")
    }
    rec["resolution_source"] = q.get("resolution_source") or "api"
    if q.get("status") not in (None, "resolved") or resolution_value(q) is None:
        rec["skip"] = "not_resolved"
        return rec, None
    p = classify(q, geocoder)
    rec.update(series_id=p.series_id, family=p.family, confidence=p.confidence, parse_notes=p.reasons)
    if p.confidence == "low" or p.family is None:
        rec["skip"] = "not_quant" if p.series_id is None else "low_confidence"
        return rec, p
    as_of = parse_iso(q["open_time"])
    guard = LeakGuard(as_of, strict=strict)
    fetcher = GuardedFetcher(http, guard, sources)
    try:
        fc = build_forecast(fetcher, p, as_of)  # LeakError (strict) propagates on purpose
        if model_override is not None:
            fc.dist = model_override(fc.dist, p)
        posted = to_posted(fc, p, q)
    except Defer as d:
        rec["skip"] = f"defer:{d.reason}"
        rec["skip_detail"] = d.detail
        rec["leak_excluded"] = dict(guard.excluded)
        return rec, p
    rec["leak_excluded"] = dict(guard.excluded)
    rec["notes"] = fc.notes
    rec["h"] = fc.h
    rec["n_obs"] = fc.n_obs
    rec["last_value"] = fc.last_value
    sc = q.get("scaling") or {}
    zp = grid_zero_point(sc.get("zero_point"), float(sc["range_min"])) if q["type"] != "binary" else None
    rec["score_quant"] = score(q, posted, zp)
    if q["type"] == "binary":
        assert isinstance(posted, float)  # to_posted's binary branch is P(yes)
        rec["p_quant"] = float(posted)
    else:
        lo90, hi90 = interval(fc.dist, 0.05, 0.95)
        rec["q05_q50_q95"] = [lo90, float(fc.dist.ppf(np.array([0.5]))[0]), hi90]
        u = pit(fc.dist, q, rng)
        rec["pit"] = u
        rec["in50"], rec["in90"] = coverage_flags(u)
    bl = _baselines(q, template_prefix)
    if not bl:  # bot tournaments: no CP and no template bots from the API
        name, f = proxy_baseline(q, fc.dist)
        bl = {name: [f]}
        rec["baseline_proxy"] = name
    for name, fs in bl.items():
        scores = [score(q, f, zp) for f in fs]
        s = float(np.median(scores))  # template: the median template bot's score
        rec[f"score_{name}"] = s
        rec[f"delta_{name}_points"] = rec["score_quant"] - s
        rec[f"delta_{name}_nats"] = points_to_nats(rec["score_quant"] - s, q["type"])
    return rec, p


# =============================================================================================
# G2a: synthetic pseudo-questions from each series (calibration only, 03b section 6)
# =============================================================================================

CHANGE_FAMILIES = {
    # family: (source, kwargs builder, transform, anchor, steps per 9-11 calendar days, history window, lookback days)
    "crypto": ("coinbase", "log", 1, "cal", 1095),
    "gold": ("lbma_gold_pm", "log", 1, "bday", 1260),
    "ar_blue": ("argentinadatos_blue", "log", 1, "bday", 280),
    "ust": ("treasury_par", "level", 1, "bday", 1260),
    "sunspot": ("silso_daily", "sqrt", 27, "cal", 1095),
}


def _steps(kind: str, days: int) -> int:
    if kind == "week":
        return max(1, round(days / 7))
    return days if kind == "cal" else max(1, round(days * 5 / 7))


MARKET_FAMILIES = {"equity", "commodity", "rates", "fx"}


def _market_g2a_series(family: str, parses: list[Parse]) -> list[tuple[str, dict, str, str]]:
    """(source, kwargs, transform, kind) per distinct series the class scored; gold:spot uses its GC=F proxy."""
    out: dict[str, tuple[str, dict, str, str]] = {}
    for p in parses:
        ms = p.market
        if ms is not None:
            kind = "week" if ms.calendar == "weekly" else "bday"
            out[ms.series_id] = (MARKET_SOURCES[ms.prefix], market_kwargs(ms.prefix, ms.symbol), ms.transform, kind)
        elif family == "gold" and p.series_id == "gold:spot":
            out["gold:spot"] = ("yahoo", {"symbol": "GC=F"}, "log", "bday")
    return [out[k] for k in sorted(out)]


def _g2a_change(
    values: np.ndarray,
    *,
    transform: str,
    anchor: int,
    kind: str,
    hist_n: int,
    n: int,
    rng,
    override,
    parse,
    span_obs: int,
) -> tuple[list[float], float]:
    """(PIT values, effective number of independent pseudo-questions = as_of span / mean horizon)."""
    us: list[float] = []
    N = values.size
    lo_i = max(min(hist_n, 250), N - span_obs - 12)
    hi_i = N - 12
    if hi_i <= lo_i:
        return us, 0.0
    Hs = []
    for _ in range(n):
        i = int(rng.integers(lo_i, hi_i))
        H = _steps(kind, int(rng.integers(9, 12)))
        Hs.append(H)
        hist = values[max(0, i - hist_n + 1) : i + 1]
        y = values[i + H]
        dist = core.fit_change_distribution(hist, float(H), transform=transform, anchor_window=anchor)
        if override:
            dist = override(dist, parse)
        hi = float(dist.cdf(y)[0])
        lo = float(dist.cdf(y - 1e-9)[0]) if transform == "sqrt" and y == 0 else hi
        us.append(lo + (hi - lo) * rng.random() if hi > lo else hi)
    return us, min(float(len(us)), (hi_i - lo_i) / float(np.mean(Hs)))


def run_g2a(
    family: str,
    parses: list[Parse],
    http: Http,
    *,
    sources: dict | None,
    now: datetime,
    n: int,
    rng,
    override: ModelOverride | None,
    strict: bool,
) -> dict | None:
    """500 pseudo-questions over the last ~3 years; as_of index i uses only observations <= i."""
    f = GuardedFetcher(http, LeakGuard(now, strict=strict), sources)
    span_days = 3 * 365
    us: list[float] = []
    n_eff = 0.0
    p0 = parses[0]
    try:
        market = _market_g2a_series(family, parses) if family in MARKET_FAMILIES | {"gold"} else []
        if market:
            per = max(1, n // len(market))
            for src, kw, transform, kind in market:
                hist_n = 260 if kind == "week" else 1260
                look = timedelta(days=span_days + (7 * hist_n if kind == "week" else int(hist_n * 1.5)) + 30)
                v = np.array([o.value for o in f.series(src, look, **kw)])
                span_obs = span_days // 7 if kind == "week" else int(span_days * 5 / 7)
                u_, ne = _g2a_change(
                    v,
                    transform=transform,
                    anchor=1,
                    kind=kind,
                    hist_n=hist_n,
                    n=per,
                    rng=rng,
                    override=override,
                    parse=p0,
                    span_obs=span_obs,
                )
                us += u_
                n_eff += ne
        elif family in CHANGE_FAMILIES:
            src, transform, anchor, kind, hist_n = CHANGE_FAMILIES[family]
            if family == "crypto":
                products = sorted({p.series_id.split(":")[1] for p in parses if p.series_id})
                per = max(1, n // len(products))
                for prod in products:
                    obs = f.series(src, timedelta(days=span_days + 1095 + 30), product=prod, granularity=86400)
                    v = np.array([o.value for o in obs])
                    u_, ne = _g2a_change(
                        v,
                        transform=transform,
                        anchor=anchor,
                        kind=kind,
                        hist_n=hist_n,
                        n=per,
                        rng=rng,
                        override=override,
                        parse=p0,
                        span_obs=span_days,
                    )
                    us += u_
                    n_eff += ne
            else:
                kw: dict[str, Any] = {}
                if family == "ust":
                    assert p0.series_id is not None  # every ust parse names its "ust:<tenor>" series
                    kw = {"tenor": int(p0.series_id.split(":")[1])}
                if family == "sunspot" and p0.series_id == "swpc:ssn":
                    src = "noaa_ssn"
                obs = f.series(src, timedelta(days=span_days + int(hist_n * 1.5) + 30), **kw)
                v = np.array([o.value for o in obs])
                span_obs = span_days if kind == "cal" else int(span_days * 5 / 7)
                u_, ne = _g2a_change(
                    v,
                    transform=transform,
                    anchor=anchor,
                    kind=kind,
                    hist_n=hist_n,
                    n=n,
                    rng=rng,
                    override=override,
                    parse=p0,
                    span_obs=span_obs,
                )
                us += u_
                n_eff += ne
        elif family == "kp":
            obs = f.series("gfz_kp", timedelta(days=span_days + 1096 + 30))
            v = np.array([o.value for o in obs])
            hist_n = 8 * 1096
            lo_i, hi_i = max(8 * 200, v.size - 8 * span_days - 8 * 12), v.size - 8 * 12
            n_eff += max(0.0, (hi_i - lo_i) / (8 * 10.0))
            for _ in range(n if hi_i > lo_i else 0):
                i = int(rng.integers(lo_i, hi_i))
                L = 8 * int(rng.integers(9, 12))
                dist = core.empirical_window_max(v[max(0, i - hist_n) : i], L)
                if override:
                    dist = override(dist, p0)
                y = float(v[i : i + L].max())
                hi, lo = float(dist.cdf(y)[0]), float(dist.cdf(y - 1e-6)[0])
                us.append(lo + (hi - lo) * rng.random())
        elif family in ("launches", "usgs_count"):
            groups: list[tuple[str, dict]] = []
            scopes: list = []
            if family == "launches":
                groups = [("ll2_launches", {})]
                scopes = sorted({p.launch for p in parses if p.launch is not None}, key=lambda sc: sc.label) or [None]
                span = (
                    365  # LL2 allows 15 req/h: one year of as_of dates (2 years of data) keeps the pull under an hour
                )
            else:
                locs = {
                    (p.location.lat, p.location.lon, p.location.radius_km, p.location.min_magnitude)
                    for p in parses
                    if p.location and p.location.lat is not None
                }
                groups = [("usgs", dict(lat=a, lon=b, radius_km=c, min_mag=d)) for a, b, c, d in sorted(locs)]
                span = span_days
            per = max(1, n // max(1, len(groups)))
            jobs = [(src, kw, sc) for src, kw in groups for sc in (scopes or [None])]
            per = max(1, n // max(1, len(jobs)))
            for src, kw, sc in jobs:
                obs = f.series(src, timedelta(days=span + 365 + 15), **kw)
                if src == "ll2_launches":
                    obs = filter_launches(obs, sc)  # calibrate the scope the questions count
                end = now.replace(hour=0, minute=0, second=0, microsecond=0)
                total = span + 365 + 14
                daily = daily_counts(obs, end, total)
                n_eff += min(float(per), (total - 11 - 365) / 10.0)
                for _ in range(per):
                    i = int(rng.integers(365, total - 11))  # as_of = start of day i
                    L = int(rng.integers(9, 12))
                    dist = count_dist(
                        daily[i - 365 : i],
                        float(L),
                        observed=0,
                        recent_days=30 if src == "usgs" else 90,
                        recent_mode="max" if src == "usgs" else "rate",
                    )
                    if override:
                        dist = override(dist, p0)
                    y = float(daily[i : i + L].sum())
                    hi, lo = float(dist.cdf(y)[0]), float(dist.cdf(y - 1)[0])
                    us.append(lo + (hi - lo) * rng.random())
        else:
            return None
    except Exception as e:  # noqa: BLE001  (a G2a fetch failure is reported, not fatal)
        if type(e).__name__ == "LeakError":
            raise
        logger.warning("G2a %s failed: %s", family, e)
        return {"n": 0, "error": str(e)}
    u = np.array(us)
    if u.size == 0:
        return {"n": 0, "error": "not enough history"}
    in50 = np.mean([(0.25 <= x <= 0.75) for x in u])
    in90 = np.mean([(0.05 <= x <= 0.95) for x in u])
    return {
        "n": int(u.size),
        "n_eff": float(min(n_eff, u.size)),
        "cov50": float(in50),
        "cov90": float(in90),
        "chi2_p": pit_chi2_p(u),
        "pit_deciles": pit_deciles(u),
    }


# =============================================================================================
# Aggregation
# =============================================================================================


def summarize(recs: list[dict]) -> dict:
    scored = [r for r in recs if "score_quant" in r]
    s: dict[str, Any] = {"n": len(scored), "n_binary": sum(r["type"] == "binary" for r in scored), "vs": {}}
    for b in BASELINES:
        d = np.array([r[f"delta_{b}_nats"] for r in scored if f"delta_{b}_nats" in r])
        dp = np.array([r[f"delta_{b}_points"] for r in scored if f"delta_{b}_points" in r])
        if d.size:
            s["vs"][b] = {
                "n": int(d.size),
                "mean_nats": float(d.mean()),
                "mean_points": float(dp.mean()),
                "ci": bootstrap_ci(d),
            }
    # chair decision 8: template bots if exposed (enough of them to judge), else the CP
    t = s["vs"].get("template")
    if t and t["n"] >= max(1, int(0.8 * s["n"])):
        s["primary"] = "template"
    else:
        s["primary"] = next((b for b in BASELINES[1:] if b in s["vs"]), "template" if t else None)
    s["n_scraped"] = sum(r.get("resolution_source", "api") != "api" for r in scored)
    u = np.array([r["pit"] for r in scored if "pit" in r])
    s["n_cal"] = int(u.size)
    s["pit_deciles"] = pit_deciles(u)
    s["chi2_p"] = pit_chi2_p(u)
    s["cov50"] = float(np.mean([r["in50"] for r in scored if "in50" in r])) if u.size else float("nan")
    s["cov90"] = float(np.mean([r["in90"] for r in scored if "in90" in r])) if u.size else float("nan")
    bins = [r for r in scored if r["type"] == "binary"]
    if bins:
        y = np.array([resolution_value(r) for r in bins], dtype=float)
        pq = np.array([r["p_quant"] for r in bins])
        s["binary"] = {
            "n": len(bins),
            "mean_p": float(pq.mean()),
            "yes_rate": float(y.mean()),
            "brier": float(np.mean((pq - y) ** 2)),
        }
    s["outliers"] = [
        f"Q{r['question_id']} ({r['delta_cp_points']:+.1f} pts): {r['title'][:90]}"
        for r in scored
        if r.get("delta_cp_points", 0) < OUTLIER_POINTS
    ]
    return s


def run(
    questions: list[dict],
    http: Http,
    *,
    strict: bool = False,
    sources: dict | None = None,
    model_override: ModelOverride | None = None,
    g2a: bool = True,
    g2a_n: int = 500,
    now: datetime | None = None,
    template_prefix: str = TEMPLATE_PREFIX,
    geocoder=None,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    now = now or datetime.now(UTC)
    if geocoder is None:
        geocoder = lambda place: geocode(http, place)  # noqa: E731
    recs, parse_of = [], {}
    for q in questions:
        r, p = replay_question(
            q,
            http,
            strict=strict,
            sources=sources,
            model_override=model_override,
            template_prefix=template_prefix,
            rng=rng,
            geocoder=geocoder,
        )
        recs.append(r)
        if p is not None and "score_quant" in r:
            parse_of[r["question_id"]] = p
    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if r.get("family"):
            by_class[r["family"]].append(r)
    classes = {}
    for fam, rs in sorted(by_class.items()):
        summ = summarize(rs)
        parses = [parse_of[r["question_id"]] for r in rs if r["question_id"] in parse_of]
        g = None
        if g2a and summ["n"] and fam not in CLASSES_WITHOUT_G2A and parses:
            g = run_g2a(
                fam,
                parses,
                http,
                sources=sources,
                now=now,
                n=g2a_n,
                rng=np.random.default_rng(seed + 1),
                override=model_override,
                strict=strict,
            )
        v = decide(summ, g, g2a_required=fam not in CLASSES_WITHOUT_G2A)
        summ["skips"] = dict(Counter(r["skip"] for r in rs if "skip" in r))
        summ["leak_excluded"] = dict(sum((Counter(r.get("leak_excluded") or {}) for r in rs), Counter()))
        classes[fam] = {"summary": summ, "g2a": g, "verdict": asdict(v)}
    return {
        "generated_at": now.isoformat().replace("+00:00", "Z"),
        "core_path": core.__file__,  # spec_from_file_location records the loaded path here
        "n_questions": len(questions),
        "skips": dict(Counter(r.get("skip", "scored") for r in recs)),
        "classes": classes,
        "records": recs,
    }


# =============================================================================================
# Report
# =============================================================================================

RESIDUAL_LEAKAGE = (
    "Known residual leakage (accepted in 03b, reported not modelled): later revisions of Kp (nowcast -> definitive), "
    "USGS magnitude reviews, SILSO EISN -> definitive values, and LL2 launch statuses read today. "
    "Kp questions that cite NOAA SWPC are replayed on GFZ history."
)


def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def render_markdown(res: dict) -> str:
    L = ["# G2 backtest report (quant module, per series class)", ""]
    L.append(
        f"Generated {res['generated_at']}. Questions read: {res['n_questions']}. Only RESOLVED questions are used."
    )
    L.append(f"Outcome counts: {', '.join(f'{k}={v}' for k, v in sorted(res['skips'].items()))}.")
    n_scr = sum(r.get("resolution_source", "api") != "api" for r in res["records"])
    L.append(
        f"Resolutions from scraped tournament cards (the API returns none for bot tournaments): "
        f"{n_scr} of {res['n_questions']} questions read; every such record carries resolution_source=scraped:<source>."
    )
    pl = res.get("pull") or {}
    if pl:
        L.append(
            f"Pull: {pl.get('n_scraped_resolutions', 0)} questions resolved from the scraped file "
            f"{pl.get('scraped_by_tournament') or {}}; not used: {pl.get('dropped') or {}} "
            f"({len(pl.get('scraped_unmatched') or [])} not in the scraped file, skipped)."
        )
    L.append("")
    L.append(
        "Units: Δ is quant minus baseline, in nats per question (ln p_quant(outcome) − ln p_base(outcome)); "
        "points = platform log-score points (numeric 50·ln, binary 100·log2). Baseline per chair decision 8: "
        "Metac template bots if exposed, else the community prediction (CP) at close. Pass rule: 03b section 6 "
        "(the task brief's fallback rule is shown as 'alt')."
    )
    L.append("")
    L.append(
        "Missing baseline: where the API gives neither template bots nor a CP (all bot-tournament questions), "
        "each question is scored against ONE proxy, marked * in the table: "
        + "; ".join(f"{k} = {v}" for k, v in PROXY_NOTE.items())
        + ". Binaries have no scraped CP, so they always fall to uniform. A verdict whose baselines are all "
        "proxies is not a pass against the bots."
    )
    L.append("")
    L.append(
        "| class | n | bin | primary | Δ vs primary (nats) | 90% CI | 95% CI | Δ pts | cov50 | cov90 | G2a cov90 | verdict | alt |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for fam, c in res["classes"].items():
        s, v, g = c["summary"], c["verdict"], c["g2a"] or {}
        prim = s.get("primary")
        ps = s["vs"].get(prim, {}) if prim else {}
        ci90 = ps.get("ci", {}).get("90", (None, None))
        ci95 = ps.get("ci", {}).get("95", (None, None))
        L.append(
            f"| {fam} | {s['n']} | {s['n_binary']} | {(prim + ('*' if prim in PROXY_NOTE else '')) if prim else '-'} | {_f(ps.get('mean_nats'), 4)} | "
            f"[{_f(ci90[0], 4)}, {_f(ci90[1], 4)}] | [{_f(ci95[0], 4)}, {_f(ci95[1], 4)}] | {_f(ps.get('mean_points'), 2)} | "
            f"{_f(s['cov50'])} | {_f(s['cov90'])} | {_f(g.get('cov90'))} | **{v['status']}** | "
            f"{'pass' if v['alt_passes'] else ('fail' if v['alt_passes'] is False else '-')} |"
        )
    L.append("")
    for fam, c in res["classes"].items():
        s, v, g = c["summary"], c["verdict"], c["g2a"]
        L.append(f"## {fam}: {v['status']}")
        L.append("")
        for k, (ok, why) in v["checks"].items():
            L.append(f"- {'✅' if ok else '❌'} {k}: {why}")
        L.append(f"- resolutions from scraped cards: {s.get('n_scraped', 0)} of {s['n']} scored")
        for b, bs in s["vs"].items():
            L.append(
                f"- vs {b}{' (PROXY)' if b in PROXY_NOTE else ''}: n={bs['n']}, mean {bs['mean_nats']:+.4f} nats ({bs['mean_points']:+.2f} pts), "
                f"90% CI [{bs['ci']['90'][0]:+.4f}, {bs['ci']['90'][1]:+.4f}], 95% CI [{bs['ci']['95'][0]:+.4f}, {bs['ci']['95'][1]:+.4f}]"
            )
        if s["n_cal"]:
            L.append(
                f"- PIT deciles (n={s['n_cal']}): {', '.join(f'{x:.2f}' for x in s['pit_deciles'])}; χ² p = {_f(s['chi2_p'])}"
            )
            L.append(f"- coverage: 50% {_f(s['cov50'])}, 90% {_f(s['cov90'])} (from the randomized PIT)")
        if s.get("binary"):
            b = s["binary"]
            L.append(
                f"- binaries: n={b['n']}, mean P(yes) {b['mean_p']:.3f} vs yes-rate {b['yes_rate']:.3f}, Brier {b['brier']:.4f}"
            )
        if g:
            if g.get("n"):
                L.append(
                    f"- G2a: n={g['n']}, cov50 {g['cov50']:.3f}, cov90 {g['cov90']:.3f}, χ² p {_f(g['chi2_p'])}; "
                    f"PIT deciles {', '.join(f'{x:.2f}' for x in g['pit_deciles'])}"
                )
            else:
                L.append(f"- G2a: not computed ({g.get('error')})")
        if v["alt_checks"]:
            L.append(f"- alt rule: {', '.join(f'{k}={"ok" if ok else "no"}' for k, ok in v['alt_checks'].items())}")
        if s.get("skips"):
            L.append(f"- not scored: {', '.join(f'{k}={n}' for k, n in sorted(s['skips'].items()))}")
        if s.get("leak_excluded"):
            L.append(f"- leak guard dropped (points at/after open time, by source): {s['leak_excluded']}")
        if v["review"]:
            L.append("- **manual review (03b rule 5)**: " + "; ".join(v["review"]))
        L.append("")
    L.append(RESIDUAL_LEAKAGE)
    L.append("")
    L += per_question_lines(res["records"])
    return "\n".join(L)


def per_question_lines(recs: list[dict]) -> list[str]:
    """Every classified question with its outcome and quant result. All are RESOLVED (chair decision 3)."""
    rows = [r for r in recs if r.get("series_id")]
    if not rows:
        return []
    L = [
        "## Per-question detail (classified, resolved questions only)",
        "",
        "| post | class | series | type | outcome | result | q05 / q50 / q95 or P(yes) | PIT | Δ pts | title |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: (str(x.get("family")), str(x.get("post_id")))):
        if "score_quant" in r:
            res_ = "scored"
            q = r.get("q05_q50_q95")
            val = f"{r['p_quant']:.3f}" if "p_quant" in r else (" / ".join(f"{x:.4g}" for x in q) if q else "")
        else:
            res_ = r.get("skip", "")
            val = (r.get("skip_detail") or "; ".join(r.get("parse_notes") or []))[:80]
        dk = next((k for k in r if k.startswith("delta_") and k.endswith("_points")), None)
        L.append(
            f"| {r.get('post_id')} | {r.get('family')} | {r.get('series_id')} | {r.get('type')} | {r.get('resolution')} | "
            f"{res_} | {val} | {_f(r.get('pit'), 3) if 'pit' in r else ''} | {_f(r.get(dk), 1) if dk else ''} | "
            f"{str(r.get('title') or '')[:70].replace('|', '/')} |"
        )
    L.append("")
    return L


def write_outputs(res: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "g2_report.md"
    js = out_dir / "g2_results.json"
    md.write_text(render_markdown(res))
    js.write_text(json.dumps(res, indent=1, default=str))
    return md, js


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="G2 backtest of the M2 quant module")
    ap.add_argument("--questions", default=str(here / "cache" / "questions.json"))
    ap.add_argument("--out", default=str(here / "out"))
    ap.add_argument("--cache-dir", default=str(here / "cache" / "series"))
    ap.add_argument(
        "--strict-leak",
        action="store_true",
        help="raise on the first data point at/after a cutoff (audit mode: providers serving whole histories will trip it by design)",
    )
    ap.add_argument("--no-g2a", action="store_true")
    ap.add_argument("--g2a-n", type=int, default=500)
    ap.add_argument("--template-prefix", default=TEMPLATE_PREFIX)
    ap.add_argument("--classes", default="", help="comma-separated class filter (e.g. crypto,ust)")
    ap.add_argument("--offline", action="store_true", help="use cached responses only")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = json.loads(Path(a.questions).read_text())
    qs = data["questions"] if isinstance(data, dict) else data
    qs = [q for q in qs if q.get("status", "resolved") == "resolved" and q.get("resolution") is not None]
    http = Http(None if a.offline else requests_transport(), cache_dir=Path(a.cache_dir), offline=a.offline)
    res = run(qs, http, strict=a.strict_leak, g2a=not a.no_g2a, g2a_n=a.g2a_n, template_prefix=a.template_prefix)
    if isinstance(data, dict):
        res["pull"] = {
            k: data.get(k) for k in ("n_scraped_resolutions", "scraped_by_tournament", "dropped", "scraped_unmatched")
        }
    if a.classes:
        keep = set(a.classes.split(","))
        res["classes"] = {k: v for k, v in res["classes"].items() if k in keep}
    md, js = write_outputs(res, Path(a.out))
    logger.info("wrote %s and %s (%d requests, %d cache hits)", md, js, http.n_requests, http.n_cache_hits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
