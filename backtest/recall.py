"""Classifier recall on the hand-labelled series questions (backtest/data/series_labels.csv).

A label marks a question as a genuine series question: one public numeric series with free
history, resolved at a date. ``shape`` is P (value at a date), B (binary threshold at a date),
X (path-dependent: max/min/touch/any day), C (count in a window) or Y (cumulative count to date).
Titles are the tournament-card titles; the live classifier also sees the resolution criteria,
so this is a lower bound on recall for short MiniBench titles.

    python -m backtest.recall            # per-family table
    python -m backtest.recall --misses   # plus every labelled title the classifier misses
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .classifier import classify

LABELS = Path(__file__).resolve().parent / "data" / "series_labels.csv"

# Series the G2 harness has a free fetcher for (registry sources reachable from the GitHub runner).
FREE_SOURCE_FAMILIES = {"crypto", "fx", "yields", "equities", "commodities", "space_weather", "earthquakes", "launches"}
NO_FREE_SOURCE = {
    "TAC",  # CoinGecko microcap, no Coinbase product
    "USDBOB",  # no free daily history for the official boliviano rate
    "USDRUB",  # CBR only; not in the ECB/Frankfurter set
    "JGB10",
    "OATBUND",
    "DIESEL_LA",
    "DRAM",
    "USDA_EGGS",
    "WB_SULPHUR",
    "AGSI",
}


def _question(row: dict) -> dict:
    t = row["tournament"]
    open_time = f"{t[10:20]}T12:00:00Z" if t.startswith("minibench-") else "2026-06-02T12:00:00Z"
    if t.startswith("fall"):
        open_time = "2026-09-15T12:00:00Z"
    return {"title": row["title"], "type": row["qtype"], "open_time": open_time}


def has_free_source(row: dict) -> bool:
    return row["family"] in FREE_SOURCE_FAMILIES and row["series"] not in NO_FREE_SOURCE


def table(rows: list[dict]) -> list[tuple[str, int, int, int]]:
    n: Counter = Counter()
    cls: Counter = Counter()
    src: Counter = Counter()
    for r in rows:
        f = r["family"]
        n[f] += 1
        p = classify(_question(r))
        if p.series_id is not None and p.confidence != "low":
            cls[f] += 1
        if has_free_source(r):
            src[f] += 1
    return [(f, n[f], cls[f], src[f]) for f in sorted(n, key=lambda k: -n[k])]


def load() -> list[dict]:
    with LABELS.open(newline="") as fh:
        return list(csv.DictReader(fh))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--misses", action="store_true")
    args = ap.parse_args(argv)
    rows = load()
    print("family\tn_series\tn_classified\tn_free_source")
    tot = [0, 0, 0]
    for f, a, b, c in table(rows):
        print(f"{f}\t{a}\t{b}\t{c}")
        tot = [tot[0] + a, tot[1] + b, tot[2] + c]
    print(f"total\t{tot[0]}\t{tot[1]}\t{tot[2]}")
    if args.misses:
        by: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            p = classify(_question(r))
            tag = "OK " if p.series_id and p.confidence != "low" else "-- "
            by[r["family"]].append(
                f"{tag}{r['shape']} {r['id']} {p.series_id} {p.confidence} {r['title'][:90]} {p.reasons}"
            )
        for f, lines in by.items():
            print(f"\n## {f}")
            print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
