"""Resolutions and CP medians scraped from rendered tournament cards, for posts the API will not resolve.

The Metaculus API returns ``resolution: null`` and no ``aggregations`` for bot-tournament posts
(MiniBench and the seasonal FutureEval tournaments), with or without the bot's token. Earlier
research read the outcome and the community-prediction median off the rendered tournament list
cards instead. This module normalizes those scrapes into ``backtest/data/scraped_resolutions.csv``
(one row per question) and loads that file for ``pull_questions``.

Resolution format (what ``scoring.resolution_value`` and ``scoring.pit`` read):
  * binary: ``yes`` / ``no``
  * numeric / discrete, in range: the value as a plain decimal string (API units)
  * numeric / discrete, out of range: ``above_upper_bound`` / ``below_lower_bound``
  * multiple choice: the option label as shown on the card
Annulled or ambiguous questions, and MC questions whose winning label the card hides, are dropped.

Card numbers carry display suffixes (``150.5k``, ``891.821029M``, ``2.0T``) and e-notation
(``-20e9``). A suffix is usually a multiplier, but on some questions it is the unit itself (summer
post 44938: range 26.95-35.05, card ``26.95M``), so the multiplier is kept only when it puts the
value in the question's API range (or near it); see ``scale_to_range``.

Build (source CSVs live outside the repo, in the research workspace):
  python -m backtest.scraped --minibench edge/e2_data/minibench_cards.csv \\
      --fall seasonal/fall/fall_resolved.csv --summer seasonal/summer/summer_questions.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("scraped")
DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "scraped_resolutions.csv"
ABOVE = "above_upper_bound"
BELOW = "below_lower_bound"
DROP_WORDS = {"annulled", "ambiguous", "hidden", ""}
SUFFIX = {"": 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9, "bn": 1e9, "T": 1e12}
_NUM = re.compile(r"^\s*(?P<num>[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?P<suf>k|K|M|B|bn|T)?\s*$")
_OOB = re.compile(r"^\s*(?P<cmp>[<>])?\s*(?P<val>.*?)\s*\((?P<side>above upper|below lower)\)\s*$")
QTYPES = {
    "bin": "binary",
    "binary": "binary",
    "num": "numeric",
    "numeric": "numeric",
    "disc": "discrete",
    "discrete": "discrete",
    "mc": "multiple_choice",
    "multiple_choice": "multiple_choice",
}

MINIBENCH_SCRAPE_DATE = "2026-12-16"  # edge/e2_data/cards_raw.txt header
FALL_SLUG, FALL_SCRAPE_DATE = "fall-futureeval-2026", "2026-12-17"  # seasonal/fall/cards_raw.txt header
SUMMER_SLUG, SUMMER_SCRAPE_DATE = "summer-futureeval-2026", "2026-12-17"  # seasonal/summer/cards_raw.txt header


@dataclass
class Scraped:
    post_id: int | None
    question_id: int | None
    tournament: str
    round: str
    qtype: str
    resolution: str
    cp_median: float | None
    range_min: float | None
    range_max: float | None
    scheduled_resolve_time: str | None
    source: str
    scrape_date: str
    raw_resolution: str
    title: str


FIELDS = [f.name for f in fields(Scraped)]


# ---------------------------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------------------------


def _float(x: str | None) -> float | None:
    if x is None:
        return None
    s = str(x).strip()
    if s in ("", "-", "?", "nan", "None"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_number(text: str) -> tuple[float, float] | None:
    """(value as printed, suffix multiplier) for card numbers like ``1,234``, ``-20e9``, ``150.5k``."""
    m = _NUM.match(text)
    if not m:
        return None
    return float(m["num"].replace(",", "")), SUFFIX[m["suf"] or ""]


def scale_to_range(value: float, mult: float, lo: float | None, hi: float | None) -> float:
    """Apply a display suffix unless the question's range says the suffix is the unit itself."""
    if mult == 1.0 or lo is None or hi is None:
        return value * mult
    span = max(hi - lo, abs(hi), abs(lo), 1e-12)
    near = lambda v: lo - span <= v <= hi + span  # noqa: E731
    scaled = value * mult
    if near(scaled) or not near(value):
        return scaled
    return value


def _fmt(v: float) -> str:
    return f"{v:.12g}"


def normalize_numeric(raw: str, lo: float | None, hi: float | None) -> str | None:
    """API-format resolution of a numeric/discrete card, or None if the text is not a value."""
    s = raw.strip()
    m = _OOB.match(s)
    if m:
        return ABOVE if m["side"] == "above upper" else BELOW
    p = parse_number(s)
    if p is None:
        return None
    v = scale_to_range(p[0], p[1], lo, hi)
    if hi is not None and v > hi:
        return ABOVE
    if lo is not None and v < lo:
        return BELOW
    return _fmt(v)


def normalize_cp(raw: str | None, lo: float | None, hi: float | None) -> float | None:
    """CP median from a card. A censored median (``<75M``) is not a location: None."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s[0] in "<>" or "=" in s:
        return None
    p = parse_number(s)
    return None if p is None else scale_to_range(p[0], p[1], lo, hi)


def normalize_resolution(raw: str, qtype: str, lo: float | None = None, hi: float | None = None) -> str | None:
    """Card text -> the API resolution string; None = drop (annulled, hidden, unparseable)."""
    s = (raw or "").strip()
    if s.lower() in DROP_WORDS:
        return None
    if qtype == "binary":
        return {"yes": "yes", "no": "no"}.get(s.lower())
    if qtype in ("numeric", "discrete"):
        return normalize_numeric(s, lo, hi)
    if qtype == "multiple_choice":
        return s
    return None


def _int(x: str | None) -> int | None:
    v = _float(x)
    return int(v) if v is not None else None


def _iso(x: str | None) -> str | None:
    s = (x or "").strip()
    if not s or s in ("-", "?"):
        return None
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=UTC)
    return d.astimezone(UTC).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------------------------
# Source readers (one per scrape layout)
# ---------------------------------------------------------------------------------------------


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def from_minibench(path: Path, drops: Counter) -> list[Scraped]:
    """edge/e2_data/minibench_cards.csv: id (post), rnd, kind, title, cp, res, qtype, lo, hi, olo, ohi."""
    out = []
    for r in _rows(path):
        qtype = QTYPES[r["qtype"] or r["kind"]]
        lo, hi = _float(r["lo"]), _float(r["hi"])
        res = normalize_resolution(r["res"], qtype, lo, hi)
        if res is None:
            drops[f"minibench:{r['res'].strip().lower() or 'blank'}"] += 1
            continue
        out.append(
            Scraped(
                post_id=_int(r["id"]),
                question_id=None,
                tournament=f"minibench-{r['rnd']}",
                round=r["rnd"],
                qtype=qtype,
                resolution=res,
                cp_median=normalize_cp(r["cp"], lo, hi) if qtype in ("numeric", "discrete") else None,
                range_min=lo,
                range_max=hi,
                scheduled_resolve_time=None,
                source="minibench_cards",
                scrape_date=MINIBENCH_SCRAPE_DATE,
                raw_resolution=r["res"],
                title=r["title"],
            )
        )
    return out


def from_fall(path: Path, drops: Counter) -> list[Scraped]:
    """seasonal/fall/fall_resolved.csv: id (post), type, sched_resolve, lo, hi, resolution, cp_card, cp_median."""
    out = []
    for r in _rows(path):
        qtype = QTYPES[r["type"]]
        lo, hi = _float(r["lo"]), _float(r["hi"])
        res = normalize_resolution(r["resolution"], qtype, lo, hi)
        if res is None:
            drops[f"fall:{r['resolution'].strip().lower() or 'blank'}"] += 1
            continue
        cp = None
        if qtype in ("numeric", "discrete"):
            cp = normalize_cp(r["cp_card"], lo, hi)
            if cp is None:
                cp = _float(r["cp_median"])
        out.append(
            Scraped(
                post_id=_int(r["id"]),
                question_id=None,
                tournament=FALL_SLUG,
                round="fall-2026",
                qtype=qtype,
                resolution=res,
                cp_median=cp,
                range_min=lo,
                range_max=hi,
                scheduled_resolve_time=_iso(r["sched_resolve"]),
                source="fall_cards",
                scrape_date=FALL_SCRAPE_DATE,
                raw_resolution=r["resolution"],
                title=r["title"],
            )
        )
    return out


def from_summer(path: Path, drops: Counter) -> list[Scraped]:
    """seasonal/summer/summer_questions.csv: id (post), qid, kind, qtype, cp, res, lo, hi, resolve, annulled."""
    out = []
    for r in _rows(path):
        qtype = QTYPES[r["qtype"] or r["kind"]]
        lo, hi = _float(r["lo"]), _float(r["hi"])
        res = None if r.get("annulled") == "True" else normalize_resolution(r["res"], qtype, lo, hi)
        if res is None:
            drops[f"summer:{r['res'].strip().lower() or 'blank'}"] += 1
            continue
        out.append(
            Scraped(
                post_id=_int(r["id"]),
                question_id=_int(r["qid"]),
                tournament=SUMMER_SLUG,
                round="summer-2026",
                qtype=qtype,
                resolution=res,
                cp_median=normalize_cp(r["cp"], lo, hi) if qtype in ("numeric", "discrete") else None,
                range_min=lo,
                range_max=hi,
                scheduled_resolve_time=_iso(r["resolve"]),
                source="summer_cards",
                scrape_date=SUMMER_SCRAPE_DATE,
                raw_resolution=r["res"],
                title=r["title"],
            )
        )
    return out


# ---------------------------------------------------------------------------------------------
# File I/O and lookup
# ---------------------------------------------------------------------------------------------


def write_csv(rows: Iterable[Scraped], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for s in rows:
            d = asdict(s)
            for k in ("cp_median", "range_min", "range_max"):
                if d[k] is not None:
                    d[k] = _fmt(d[k])
            w.writerow({k: "" if v is None else v for k, v in d.items()})
            n += 1
    return n


def read_csv(path: Path = DEFAULT_PATH) -> list[Scraped]:
    out = []
    for r in _rows(path):
        out.append(
            Scraped(
                post_id=_int(r["post_id"]),
                question_id=_int(r["question_id"]),
                tournament=r["tournament"],
                round=r["round"],
                qtype=r["qtype"],
                resolution=r["resolution"],
                cp_median=_float(r["cp_median"]),
                range_min=_float(r["range_min"]),
                range_max=_float(r["range_max"]),
                scheduled_resolve_time=r["scheduled_resolve_time"] or None,
                source=r["source"],
                scrape_date=r["scrape_date"],
                raw_resolution=r["raw_resolution"],
                title=r["title"],
            )
        )
    return out


class ScrapedIndex:
    """Lookup by post id (single-question posts only) and then by question id."""

    def __init__(self, rows: Iterable[Scraped]):
        self.rows = list(rows)
        self.by_post: dict[int, Scraped] = {}
        self.by_question: dict[int, Scraped] = {}
        for s in self.rows:
            if s.post_id is not None:
                self.by_post.setdefault(s.post_id, s)
            if s.question_id is not None:
                self.by_question.setdefault(s.question_id, s)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> ScrapedIndex:
        return cls(read_csv(path))

    def match(self, post_id: int | None, question_id: int | None, *, group: bool) -> tuple[Scraped | None, str]:
        """(row, 'post_id' | 'question_id' | ''). A group post's id names several questions, so it is not used."""
        if not group and post_id is not None and post_id in self.by_post:
            return self.by_post[post_id], "post_id"
        if question_id is not None and question_id in self.by_question:
            return self.by_question[question_id], "question_id"
        return None, ""


def build(minibench: Path | None, fall: Path | None, summer: Path | None) -> tuple[list[Scraped], Counter]:
    drops: Counter = Counter()
    rows: list[Scraped] = []
    if minibench:
        rows += from_minibench(minibench, drops)
    if fall:
        rows += from_fall(fall, drops)
    if summer:
        rows += from_summer(summer, drops)
    seen: set[tuple[str, int | None]] = set()
    uniq = []
    for s in rows:
        key = (s.tournament, s.post_id)
        if key in seen:
            drops["duplicate"] += 1
            continue
        seen.add(key)
        uniq.append(s)
    return uniq, drops


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build backtest/data/scraped_resolutions.csv from the card scrapes")
    ap.add_argument("--minibench", type=Path)
    ap.add_argument("--fall", type=Path)
    ap.add_argument("--summer", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_PATH)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rows, drops = build(a.minibench, a.fall, a.summer)
    n = write_csv(rows, a.out)
    by = Counter((s.tournament.split("-20")[0] if s.tournament.startswith("minibench") else s.tournament) for s in rows)
    logger.info("wrote %s: %d rows; by tournament %s; dropped %s", a.out, n, dict(by), dict(drops))
    return 0


if __name__ == "__main__":
    sys.exit(main())
