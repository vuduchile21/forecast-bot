"""Synthetic resolved questions from a known Student-t random walk (the metric test-of-the-test).

The series is a daily log-price random walk with iid t(df) steps. Questions are written in the
pull format (titles the classifier parses as ``cb:BTC-USD``), served by ``SyntheticCoinbase``
through the same ``GuardedFetcher`` as live data. Baselines are put where the pull puts them
(``cp`` = the community prediction slot), so the whole G2 pipeline runs unchanged.

``true_cdf_on_grid`` gives the TRUE predictive distribution (Monte Carlo of the known walk), which
is independent of quant/core.py: the "correct" baseline in the reverse test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np

from ._core import core
from .leakguard import Obs


@dataclass
class TWalk:
    start: datetime  # first candle start (00:00 UTC)
    log_price: np.ndarray  # close of candle k (candle k starts at start + k days)
    df: float
    scale: float  # step = scale * t(df)

    def close_at(self, day: datetime) -> float:
        k = int((day - self.start).total_seconds() // 86400)
        return float(np.exp(self.log_price[k]))

    def index_of(self, day: datetime) -> int:
        return int((day - self.start).total_seconds() // 86400)


def make_walk(
    n_days: int = 2600,
    *,
    df: float = 3.0,
    daily_sd: float = 0.03,
    end: datetime = datetime(2026, 11, 30, tzinfo=UTC),
    seed: int = 7,
    p0: float = 60_000.0,
) -> TWalk:
    rng = np.random.default_rng(seed)
    scale = daily_sd / np.sqrt(df / (df - 2))
    steps = scale * rng.standard_t(df, size=n_days)
    lp = np.log(p0) + np.cumsum(steps)
    return TWalk(start=end - timedelta(days=n_days), log_price=lp, df=df, scale=scale)


@dataclass
class SyntheticCoinbase:
    """Drop-in for sources.Coinbase serving one walk per product as daily candles (close = walk value)."""

    walks: dict[str, TWalk] | TWalk
    planted: list[Obs] = field(default_factory=list)  # extra points (leak tests)
    name: str = "coinbase"

    def raw(self, http, start: datetime, end: datetime, *, product: str, granularity: int = 86400) -> list[Obs]:
        assert granularity == 86400, "synthetic series is daily"
        walk = self.walks if isinstance(self.walks, TWalk) else self.walks[product]
        out = []
        # Like the real source, serve whole cached chunks: points past `end` ARE returned (the guard must drop them).
        for k in range(walk.log_price.size):
            t = walk.start + timedelta(days=k)
            if t + timedelta(days=1) < start:
                continue
            out.append(Obs(t=t, available_at=t + timedelta(days=1), value=float(np.exp(walk.log_price[k]))))
        return sorted(out + list(self.planted), key=lambda o: o.t)


def true_samples(walk: TWalk, last_idx: int, H: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Samples of the close H candles after candle ``last_idx`` under the known walk."""
    steps = walk.scale * rng.standard_t(walk.df, size=(n, H))
    return np.exp(walk.log_price[last_idx] + steps.sum(axis=1))


@dataclass(frozen=True)
class SampleDist:
    """Empirical CDF of Monte Carlo samples, with the .cdf() interface core.cdf_on_grid needs."""

    s: np.ndarray

    def cdf(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        return np.searchsorted(self.s, x, side="right") / self.s.size

    def ppf(self, q):
        return np.quantile(self.s, np.atleast_1d(q))


def narrow(dist, factor: float):
    """Scale a SampleDist's spread around its median (factor < 1 narrows)."""
    med = np.median(dist.s)
    return SampleDist(np.sort(med * np.exp(factor * np.log(dist.s / med))))


NAMES = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "SOL-USD": "Solana"}


def make_questions(
    walk: TWalk,
    *,
    n_numeric: int = 60,
    n_binary: int = 40,
    seed: int = 11,
    baseline: str = "narrow",
    narrow_factor: float = 0.5,
    mc: int = 40_000,
    first_open_idx: int | None = None,
    product: str = "BTC-USD",
    id_base: int = 900000,
) -> list[dict]:
    """Resolved questions in the pull format. baseline: 'narrow' (true dist narrowed) or 'true' (correct)."""
    rng = np.random.default_rng(seed)
    N = walk.log_price.size
    lo_i = first_open_idx if first_open_idx is not None else N - 450
    qs = []
    for j in range(n_numeric + n_binary):
        is_bin = j >= n_numeric
        k_open = int(rng.integers(lo_i, N - 13))  # open on day k_open at 12:00 UTC; last closed candle = k_open - 1
        H_days = int(rng.integers(9, 12))
        open_time = walk.start + timedelta(days=k_open, hours=12)
        target_day = walk.start + timedelta(days=k_open + H_days)  # close of this candle = value at target_day + 1d
        last_idx = k_open - 1
        H = (k_open + H_days) - last_idx
        outcome = float(np.exp(walk.log_price[k_open + H_days]))
        last = float(np.exp(walk.log_price[last_idx]))
        truth = SampleDist(np.sort(true_samples(walk, last_idx, H, mc, rng)))
        base = truth if baseline == "true" else narrow(truth, narrow_factor)
        date_s = target_day.strftime("%B %d, %Y").replace(" 0", " ")
        q: dict[str, Any] = {
            "post_id": id_base + j,
            "question_id": id_base + j,
            "tournament": "synthetic",
            "status": "resolved",
            "open_time": open_time.isoformat().replace("+00:00", "Z"),
            "actual_close_time": (open_time + timedelta(hours=3)).isoformat().replace("+00:00", "Z"),
            "resolution_criteria": f"Resolves to the Coinbase {product} daily candle close (UTC) for the stated date.",
            "fine_print": "",
            "bot_forecasts": [],
            "template_bots": [],
        }
        if not is_bin:
            sd_h = walk.scale * np.sqrt(3.0) * np.sqrt(H)
            lo, hi = last * np.exp(-4 * sd_h), last * np.exp(4 * sd_h)
            grid = core.build_value_grid(lo, hi, 201, None)
            res = "above_upper_bound" if outcome > hi else ("below_lower_bound" if outcome < lo else repr(outcome))
            cdf = core.cdf_on_grid(base, lower=lo, upper=hi, open_lower=True, open_upper=True)
            q.update(
                type="numeric",
                title=f"What will the closing price of {product} on Coinbase be on {date_s}?",
                scaling={
                    "range_min": lo,
                    "range_max": hi,
                    "zero_point": None,
                    "continuous_range": [float(x) for x in grid],
                },
                open_lower_bound=True,
                open_upper_bound=True,
                resolution=res,
                cp={"forecast_values": cdf, "start_time": q["open_time"]},
            )
        else:
            sd_h = walk.scale * np.sqrt(3.0) * np.sqrt(H)
            thr = float(round(last * np.exp(rng.uniform(-1.5, 1.5) * sd_h), 2))
            p = float(np.clip(1.0 - base.cdf(thr)[0], 0.001, 0.999))
            q.update(
                type="binary",
                title=f"Will {NAMES[product]}'s daily close on Coinbase be above ${thr:,.2f} on {date_s}?",
                scaling=None,
                resolution="yes" if outcome > thr else "no",
                cp={"forecast_values": [1 - p, p], "p_yes": p, "start_time": q["open_time"]},
            )
        qs.append(q)
    return qs


def make_universe(
    products=("BTC-USD", "ETH-USD", "SOL-USD"),
    *,
    seed: int = 7,
    n_numeric: int = 40,
    n_binary: int = 25,
    baseline: str = "narrow",
    spread_days: int = 1000,
):
    """Independent walks per product and questions spread over ~3 years (few overlapping outcome windows).

    Returns (walks, questions, now)."""
    walks = {p: make_walk(seed=seed * 101 + i, p0=[60_000.0, 3_000.0, 150.0][i % 3]) for i, p in enumerate(products)}
    qs: list[dict] = []
    for i, (p, w) in enumerate(walks.items()):
        qs += make_questions(
            w,
            n_numeric=n_numeric,
            n_binary=n_binary,
            seed=seed * 7 + i,
            baseline=baseline,
            product=p,
            first_open_idx=w.log_price.size - spread_days,
            id_base=900000 + 1000 * i,
        )
    w0 = next(iter(walks.values()))
    return walks, qs, w0.start + timedelta(days=w0.log_price.size + 1)


def narrow_model(factor: float = 0.6):
    """A model_override that narrows any core.ChangeDist (bypasses ChangeDist.adjusted's never-narrow clamp on purpose)."""
    from dataclasses import replace

    def _f(dist, parse):
        return replace(dist, widen=dist.widen * factor)

    return _f
