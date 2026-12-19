"""Pull RESOLVED questions from the Metaculus API for the G2 backtest, and cache them as JSON.

Endpoints and fields mirror nostream (branch tony-bot):

* ``GET /api/posts/?tournaments=<slug>&statuses=resolved&with_cp=true&limit=100&offset=<k>``
  with ``Authorization: Token <METACULUS_TOKEN>``; paging stops on an empty page or a null
  ``next``. Same call as ``metaculus_bot/performance_analysis/collector.fetch_resolved_questions``.
* ``GET /api/projects/tournaments/<slug>/``: existence probe for a candidate slug, a 404 meaning
  "no such project". Same call as ``scripts/probe_slugs.py``.
* A post holds one ``question`` or a ``group_of_questions.questions`` list
  (``collector.questions_on_post``). ``[PRACTICE]`` posts and ``date`` / multiple-choice /
  ``multi_resolution`` questions are skipped, as the collector does.

Question fields read (all from ``collector._process_single_question`` unless marked):
  id, title, type, resolution, scaling{range_min, range_max, zero_point, continuous_range},
  open_lower_bound, open_upper_bound, open_time, actual_resolve_time, scheduled_resolve_time,
  inbound_outcome_count (03b 1.1), resolution_criteria / fine_print / description (present in
  nostream's recorded payload tests/data/mantic_series1_discrete_post_643_2026_09_08.json),
  actual_close_time / scheduled_close_time / spot_scoring_time / cp_reveal_time (same recording),
  status (post level, same recording).

Aggregates:
  * Community prediction at close: ``question.aggregations.recency_weighted.latest`` with
    ``forecast_values`` (the full CDF, or [p_no, p_yes] for a binary) and ``start_time``. Key names
    confirmed on nostream's recorded Mantic payloads (a Metaculus fork, same API).
    UNVERIFIED on metaculus.com: that ``latest`` is populated for a resolved MiniBench question
    and that it is the CP in force at close (checked here: ``start_time <= actual_close_time``).
    UNVERIFIED: binary ``forecast_values == [p_no, p_yes]`` (nostream reads ``my_forecasts`` that way;
    for the aggregate, ``centers[0]`` is used as a fallback).
    ``history`` entries on the list page carry no ``forecast_values`` (recorded payload), so only
    ``latest`` gives a scorable CP.
  * Individual bot forecasts: ``aggregations.recency_weighted.score_data.disagreement_forecasts.forecasts[]``
    with ``author_id``, ``author_username``, ``start_time``, ``end_time``, ``values``. Read by nostream
    (``scripts/supply_probe_platforms._public_snapshot_authors``) and verified on Mantic only.
    UNVERIFIED on metaculus.com. When present, the Metac template bots are the entries whose
    username starts with ``metac-`` (UNVERIFIED naming for 2026).
  * Template-bot comments (``/api/comments/?post=<id>``, 03b 6(c)) are NOT read: per-post comment
    listing for other authors is UNVERIFIED and nostream only lists comments by author.

Privacy (chair decision 3): only ``statuses=resolved`` is requested, and any question whose own
``status`` is not ``resolved`` or whose ``resolution`` is null is dropped before anything is written.

Scraped resolutions: for bot-tournament posts the API returns ``resolution: null`` and no
``aggregations`` even with the bot's token. Such a question is kept only if it appears in
``backtest/data/scraped_resolutions.csv`` (``scraped.py``; matched by post id, then question id),
its status is ``resolved`` or ``closed``, and its scheduled resolve time is in the past. The
resolution and the CP median then come from the scraped row, and the record carries
``resolution_source = "scraped:<source>"``. Unmatched questions are counted and skipped; the pull
summary lists them by id only.

Usage:
  METACULUS_TOKEN=... python -m backtest.pull_questions --out backtest/cache/questions.json
  python -m backtest.pull_questions --slugs minibench-2026-11-30,fall-futureeval-2026
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "backtest"

from .net import Http, HttpError, requests_transport
from .scraped import DEFAULT_PATH as SCRAPED_PATH
from .scraped import ScrapedIndex

logger = logging.getLogger("pull_questions")

BASE_URL = "https://www.metaculus.com/api"
PAGE_SIZE = 100
TOKEN_ENV = "METACULUS_TOKEN"
SEASONAL_SLUGS = ("summer-futureeval-2026", "fall-futureeval-2026")
SUPPORTED_TYPES = ("binary", "numeric", "discrete")
TEMPLATE_PREFIX = "metac-"


def minibench_candidates(
    latest: date = date(2026, 11, 30), earliest: date = date(2026, 6, 1), jitter_days: int = 1
) -> list[str]:
    """MiniBench slugs ``minibench-YYYY-MM-DD`` (format UNVERIFIED, 03b section 6), every 14 days back from
    ``latest`` to ``earliest``, each with +-``jitter_days`` in case a round started a day off-grid."""
    out: list[str] = []
    d = latest
    while d >= earliest:
        for j in [0] + [s * k for k in range(1, jitter_days + 1) for s in (-1, 1)]:
            out.append(f"minibench-{(d + timedelta(days=j)).isoformat()}")
        d -= timedelta(days=14)
    return out


class MetaculusClient:
    def __init__(self, http: Http, token: str | None, base_url: str = BASE_URL):
        self.http = http
        self.base_url = base_url
        self.headers = {"Authorization": f"Token {token}"} if token else {}

    def get(
        self, path: str, params: dict[str, Any] | None = None, *, cache: bool = True, cache_extra: str = ""
    ) -> dict:
        # cache key excludes the token (it is a header, not part of the URL)
        return self.http.get(
            f"{self.base_url}{path}", params, headers=self.headers, cache=cache, cache_key_extra=cache_extra
        ).json()

    def project_exists(self, slug: str) -> bool | None:
        try:
            self.get(f"/projects/tournaments/{slug}/", cache=False)
            return True
        except HttpError as e:
            if e.status == 404:
                return False
            logger.warning("probe %s: %s", slug, e)
            return None

    def resolved_posts(self, slug: str, *, now: datetime | None = None) -> list[dict]:
        """Every resolved post of ``slug``, SANITIZED (QA5 N-15).

        The listing is read under the bot's token, so a raw page carries the bot's own forecasts and, on a group
        post, sibling sub-questions that may still be open. Raw pages are never cached: each page is fetched with
        the cache off, reduced by ``sanitize_post`` to closed or resolved questions with every user-specific field
        dropped, and only that reduced page is cached (re-pulled once a day).
        """
        now = now or datetime.now(UTC)
        posts: list[dict] = []
        offset = 0
        day = now.date().isoformat()
        while True:
            params = {
                "tournaments": slug,
                "statuses": "resolved",
                "with_cp": "true",
                "limit": PAGE_SIZE,
                "offset": offset,
            }
            key = f"sanitized:{self.base_url}/posts/?{urlencode(sorted(params.items()))}#day={day}"
            page: dict[str, Any] | None = self.http.cache_get_json(key)
            if page is None:
                data = self.get("/posts/", params, cache=False)
                raw = data.get("results", [])
                page = {
                    "results": [p for p in (sanitize_post(r, now) for r in raw) if p is not None],
                    "raw_count": len(raw),
                    "has_next": data.get("next") is not None,
                }
                self.http.cache_put_json(key, page)
            posts.extend(page["results"])
            logger.info("%s: offset=%d got %d posts (%d kept)", slug, offset, page["raw_count"], len(page["results"]))
            if not page["raw_count"] or not page["has_next"]:
                break
            offset += PAGE_SIZE
        return posts


# QA5 N-15: fields that describe the reading USER (the bot's token), never the question; dropped before caching.
_USER_FIELD_PREFIXES = ("my_", "user_")
_USER_FIELDS = frozenset({"subscriptions", "vote", "is_current_user_author", "unread_comment_count"})
_DONE_STATUSES = frozenset({"resolved", "closed"})


def _strip_user_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_user_fields(v)
            for k, v in obj.items()
            if k not in _USER_FIELDS and not k.startswith(_USER_FIELD_PREFIXES)
        }
    if isinstance(obj, list):
        return [_strip_user_fields(v) for v in obj]
    return obj


def _parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def question_is_done(q: dict, now: datetime) -> bool:
    """Closed or resolved, with its close time in the past (a missing or future close is not done)."""
    if q.get("status") not in _DONE_STATUSES:
        return False
    close = _parse_dt(q.get("actual_close_time") or q.get("scheduled_close_time"))
    return close is not None and close <= now


def sanitize_post(post: dict, now: datetime) -> dict | None:
    """The post with only its closed-or-resolved questions and no user-specific fields; None if none is left.

    On a group post an open (or upcoming) sibling sub-question is dropped, not kept beside its resolved siblings.
    """
    clean = _strip_user_fields(post)
    group = clean.get("group_of_questions")
    if isinstance(group, dict):
        kept = [q for q in group.get("questions") or [] if isinstance(q, dict) and question_is_done(q, now)]
        if not kept:
            return None
        clean["group_of_questions"] = {**group, "questions": kept}
        return clean
    q = clean.get("question")
    if not isinstance(q, dict) or not question_is_done(q, now):
        return None
    return clean


def questions_on_post(post: dict) -> list[dict]:
    """nostream collector.questions_on_post."""
    group = post.get("group_of_questions")
    if group is not None:
        return list(group.get("questions") or [])
    q = post.get("question")
    return [q] if isinstance(q, dict) else []


def _binary_p(values: list[float] | None, centers: list[float] | None = None) -> float | None:
    if values and len(values) == 2:
        return float(values[1])  # [p_no, p_yes]  (UNVERIFIED for aggregates)
    if values and len(values) == 1:
        return float(values[0])
    if centers:
        return float(centers[0])
    return None


def _ts(x) -> str | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return datetime.fromtimestamp(float(x), UTC).isoformat().replace("+00:00", "Z")
    return str(x)


def _scraped_resolution(
    post: dict, q: dict, status: str | None, scraped: ScrapedIndex | None, now: datetime
) -> tuple[dict | None, str]:
    """Fill-in for a question the API leaves unresolved: ({resolution, ...}, '') or (None, skip reason)."""
    if scraped is None:
        return None, "api_unresolved"
    row, by = scraped.match(post.get("id"), q.get("id"), group=post.get("group_of_questions") is not None)
    if row is None:
        return None, "scraped_unmatched"
    if status not in ("resolved", "closed"):
        return None, f"scraped_status_{status}"
    if row.qtype != q.get("type"):
        return None, "scraped_type_mismatch"
    sched = q.get("scheduled_resolve_time") or row.scheduled_resolve_time
    if not sched or _dt(_ts(sched) or "") > now:
        return None, "scraped_resolve_time_not_past"
    res = row.resolution
    sc = q.get("scaling") or {}
    if row.qtype in ("numeric", "discrete") and res not in ("above_upper_bound", "below_lower_bound"):
        lo, hi = sc.get("range_min"), sc.get("range_max")
        v = float(res)
        if hi is not None and v > float(hi):
            res = "above_upper_bound"  # the scrape's range and the API's disagree: the API's governs
        elif lo is not None and v < float(lo):
            res = "below_lower_bound"
    return {
        "resolution": res,
        "source": f"scraped:{row.source}",
        "matched_by": by,
        "cp_median": row.cp_median,
        "scrape_date": row.scrape_date,
    }, ""


def extract_question(
    post: dict,
    q: dict,
    slug: str,
    template_prefix: str = TEMPLATE_PREFIX,
    *,
    scraped: ScrapedIndex | None = None,
    now: datetime | None = None,
    reasons: Counter | None = None,
) -> dict | None:
    """One normalized record, or None if the question is not usable (or not resolved).

    ``reasons`` (optional) counts why a question was dropped."""
    qtype = q.get("type")
    status = q.get("status") or post.get("status")

    def drop(why: str) -> None:
        if reasons is not None:
            reasons[why] += 1

    if qtype not in SUPPORTED_TYPES or q.get("multi_resolution") is True:
        return drop("unsupported_type")
    if str(post.get("title", "")).startswith("[PRACTICE]"):
        return drop("practice")
    fill = None
    if status != "resolved" or q.get("resolution") is None:
        fill, why = _scraped_resolution(post, q, status, scraped, now or datetime.now(UTC))
        if fill is None:
            return drop(why)
    resolution = fill["resolution"] if fill else str(q["resolution"])
    if resolution in ("annulled", "ambiguous"):
        return drop("annulled")
    sc = q.get("scaling") or {}
    agg = (q.get("aggregations") or {}).get("recency_weighted") or {}
    latest = agg.get("latest") or None
    close = q.get("actual_close_time") or q.get("scheduled_close_time")
    cp = None
    if latest and latest.get("forecast_values") is not None:
        cp = {
            "forecast_values": latest.get("forecast_values"),
            "centers": latest.get("centers"),
            "start_time": _ts(latest.get("start_time")),
            "end_time": _ts(latest.get("end_time")),
            "forecaster_count": latest.get("forecaster_count"),
        }
        if qtype == "binary":
            cp["p_yes"] = _binary_p(latest.get("forecast_values"), latest.get("centers"))
        if close and cp["start_time"] and _dt(cp["start_time"]) > _dt(close):
            cp["after_close"] = True  # should not happen for a closed question; flagged, not used
    bots = []
    dis = ((agg.get("score_data") or {}).get("disagreement_forecasts") or {}).get("forecasts") or []
    for f in dis:
        b = {
            "author_id": f.get("author_id"),
            "author_username": f.get("author_username"),
            "start_time": _ts(f.get("start_time")),
            "end_time": _ts(f.get("end_time")),
            "values": f.get("values"),
        }
        if qtype == "binary":
            b["p_yes"] = _binary_p(f.get("values"))
        bots.append(b)
    return {
        "post_id": post.get("id"),
        "question_id": q.get("id"),
        "tournament": slug,
        "title": q.get("title") or post.get("title"),
        "type": qtype,
        "resolution_criteria": q.get("resolution_criteria") or "",
        "fine_print": q.get("fine_print") or "",
        "description": q.get("description") or "",
        "unit": q.get("unit") or "",
        "scaling": {
            k: sc.get(k)
            for k in ("range_min", "range_max", "zero_point", "nominal_min", "nominal_max", "continuous_range")
        }
        if sc
        else None,
        "open_lower_bound": q.get("open_lower_bound", sc.get("open_lower_bound")),
        "open_upper_bound": q.get("open_upper_bound", sc.get("open_upper_bound")),
        "inbound_outcome_count": q.get("inbound_outcome_count", sc.get("inbound_outcome_count")),
        "open_time": q.get("open_time") or post.get("open_time"),
        "actual_close_time": q.get("actual_close_time"),
        "scheduled_close_time": q.get("scheduled_close_time"),
        "spot_scoring_time": q.get("spot_scoring_time"),
        "scheduled_resolve_time": q.get("scheduled_resolve_time"),
        "actual_resolve_time": q.get("actual_resolve_time"),
        "resolution": resolution,
        "status": "resolved" if fill else status,
        "api_status": status,
        "resolution_source": fill["source"] if fill else "api",
        "scraped_matched_by": fill["matched_by"] if fill else None,
        "cp": cp,
        "cp_median": fill["cp_median"] if fill and qtype != "binary" else None,
        "bot_forecasts": bots,
        "template_bots": [
            b["author_username"] for b in bots if str(b.get("author_username") or "").startswith(template_prefix)
        ],
    }


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(UTC)


def pull(
    client: MetaculusClient,
    slugs: list[str],
    *,
    probe: bool = True,
    template_prefix: str = TEMPLATE_PREFIX,
    scraped: ScrapedIndex | None = None,
    now: datetime | None = None,
) -> dict:
    found, absent, unknown = [], [], []
    records: list[dict] = []
    seen: set[int] = set()
    now = now or datetime.now(UTC)
    reasons: Counter = Counter()
    unmatched: list[dict] = []
    for slug in slugs:
        if probe:
            ex = client.project_exists(slug)
            if ex is False:
                absent.append(slug)
                continue
            if ex is None:
                unknown.append(slug)
        try:
            posts = client.resolved_posts(slug, now=now)
        except HttpError as e:
            logger.warning("%s: %s", slug, e)
            unknown.append(slug)
            continue
        found.append(slug)
        for post in posts:
            for q in questions_on_post(post):
                before = reasons["scraped_unmatched"]
                rec = extract_question(post, q, slug, template_prefix, scraped=scraped, now=now, reasons=reasons)
                if reasons["scraped_unmatched"] > before:
                    # ids only: an unmatched question may still be open, and nothing about it is written
                    unmatched.append({"tournament": slug, "post_id": post.get("id"), "question_id": q.get("id")})
                if rec and rec["question_id"] not in seen:
                    seen.add(rec["question_id"])
                    records.append(rec)
    return {
        "pulled_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "slugs_found": found,
        "slugs_absent": absent,
        "slugs_unknown": unknown,
        "n_questions": len(records),
        "n_scraped_resolutions": sum(r["resolution_source"] != "api" for r in records),
        "scraped_by_tournament": dict(Counter(r["tournament"] for r in records if r["resolution_source"] != "api")),
        "dropped": dict(reasons),
        "scraped_unmatched": unmatched,
        "questions": records,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--slugs", default="", help="comma-separated; default = MiniBench candidates + seasonal")
    ap.add_argument("--latest-minibench", default="2026-11-30")
    ap.add_argument("--earliest-minibench", default="2026-06-01")
    ap.add_argument("--jitter-days", type=int, default=1)
    ap.add_argument("--no-probe", action="store_true", help="skip the /projects/tournaments/<slug>/ existence probe")
    ap.add_argument("--cache-dir", default=str(Path(__file__).parent / "cache" / "metaculus"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "cache" / "questions.json"))
    ap.add_argument("--min-interval", type=float, default=1.0, help="seconds between requests (default 1 req/s)")
    ap.add_argument("--template-prefix", default=TEMPLATE_PREFIX)
    ap.add_argument(
        "--scraped",
        default=str(SCRAPED_PATH),
        help="card-scraped resolutions for posts the API leaves unresolved ('' to disable)",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = os.environ.get(TOKEN_ENV)
    if not token:
        logger.error("%s is not set", TOKEN_ENV)
        return 2
    slugs = [s.strip() for s in a.slugs.split(",") if s.strip()] or (
        minibench_candidates(
            date.fromisoformat(a.latest_minibench), date.fromisoformat(a.earliest_minibench), a.jitter_days
        )
        + list(SEASONAL_SLUGS)
    )
    http = Http(requests_transport(), cache_dir=Path(a.cache_dir), min_interval=a.min_interval)
    scraped = ScrapedIndex.load(Path(a.scraped)) if a.scraped else None
    res = pull(
        MetaculusClient(http, token),
        slugs,
        probe=not a.no_probe,
        template_prefix=a.template_prefix,
        scraped=scraped,
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    n_cp = sum(1 for q in res["questions"] if q["cp"])
    n_t = sum(1 for q in res["questions"] if q["template_bots"])
    logger.info(
        "wrote %s: %d resolved questions from %d slugs (%d with CP, %d with template-bot forecasts); "
        "absent=%d unknown=%d; %d requests, %d cache hits",
        out,
        res["n_questions"],
        len(res["slugs_found"]),
        n_cp,
        n_t,
        len(res["slugs_absent"]),
        len(res["slugs_unknown"]),
        http.n_requests,
        http.n_cache_hits,
    )
    logger.info(
        "resolutions from scraped cards: %d %s; dropped %s; %d unmatched in the scraped file (skipped)",
        res["n_scraped_resolutions"],
        res["scraped_by_tournament"],
        res["dropped"],
        len(res["scraped_unmatched"]),
    )
    return 0 if res["n_questions"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
