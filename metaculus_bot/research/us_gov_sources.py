"""Congress.gov and Federal Register research providers (edges-2 item 5, 17_seasonal_plan_locked "Build" 5).

US politics and legal questions are 15-20% of the seasonal mix, and the research had only a generic
congress.gov page fetch. These two official APIs give the DATED action history the soft-clock rule asks
the members to price:

* **Congress.gov API v3** (``api.congress.gov``; free key from api.data.gov, 5,000 requests/hour). Bill
  actions for an explicit bill number in the question (H.R. 1234, S. 56, H.J.Res. 7, ...) and the
  nomination record for a named nominee (matched on the current Congress's nominations list). The key is
  the ``CONGRESS_API_KEY`` secret, sent in the ``X-Api-Key`` header so it never sits in a URL or a log;
  without it the provider skips with one log line.
* **Federal Register API v1** (``www.federalregister.gov/api/v1``; no key). Executive orders (with the
  count signed since a window start, for "how many executive orders" questions), proclamations and
  memoranda, and agency rules (final, proposed, interim), newest first.

Each provider has its own classifier (the router): it renders ``""`` for every question outside its
family, so both are free to run on every question in every tier above FLOOR. Endpoint shapes are from
each API's public documentation; the sandbox cannot reach either host, so none was live-tested.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol

from forecasting_tools.data_models.questions import MetaculusQuestion

from metaculus_bot.constants import PROJECT_USER_AGENT
from metaculus_bot.research.http_fetch import build_session, read_body_capped
from metaculus_bot.research.providers import ResearchCallable

logger = logging.getLogger(__name__)

US_GOV_SOURCES_ENABLED_ENV = "US_GOV_SOURCES_ENABLED"
CONGRESS_API_KEY_ENV = "CONGRESS_API_KEY"
CONGRESS_API_BASE = "https://api.congress.gov/v3"
FEDERAL_REGISTER_API = "https://www.federalregister.gov/api/v1/documents.json"
CONGRESS_SECTION_HEADER = "## Congress.gov (bill actions, nominations)"
FEDERAL_REGISTER_SECTION_HEADER = "## Federal Register (executive orders, rules)"

US_GOV_TIMEOUT_S = 30.0
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_ACTIONS = 12
MAX_DOCUMENTS = 8
MAX_NOMINATIONS = 2
NOMINATION_LIST_LIMIT = 250

# --------------------------------------------------------------------------------------- routers

_BILL_TYPES = (
    # (regex for the printed prefix, the API's bill type); longest prefixes first so H.J.Res. is not H.R.
    (r"H\.?\s?J\.?\s?Res\.?", "hjres"),
    (r"S\.?\s?J\.?\s?Res\.?", "sjres"),
    (r"H\.?\s?Con\.?\s?Res\.?", "hconres"),
    (r"S\.?\s?Con\.?\s?Res\.?", "sconres"),
    (r"H\.?\s?Res\.?", "hres"),
    (r"S\.?\s?Res\.?", "sres"),
    (r"H\.?\s?R\.?", "hr"),
    (r"S\.?", "s"),
)
_BILL_RE = re.compile(
    r"(?<![A-Za-z.])(?P<prefix>" + "|".join(f"(?:{p})" for p, _ in _BILL_TYPES) + r")\s?(?P<number>\d{1,5})\b"
)
_NOMINATION_RE = re.compile(r"\b(confirm(?:s|ed|ation)?|nominat(?:e|ed|ion|ions)|nominee)\b", re.I)
_SENATE_RE = re.compile(r"\bSenate\b")
# "Will the Senate confirm Jane Q. Doe as ..." / "Will Jane Doe be confirmed as ..." / "nominee Jane Doe"
_NAME = r"(?P<name>[A-Z][a-z'\-]+(?:\s+(?:[A-Z]\.|[A-Z][a-z'\-]+)){1,3})"
_NAME_PATTERNS = (
    re.compile(r"\bconfirm\s+" + _NAME),
    re.compile(r"\bnominee\s+" + _NAME),
    re.compile(r"\bnomination of\s+" + _NAME),
    re.compile(r"^\s*Will\s+" + _NAME + r"\s+be\s+confirmed"),
)
_NOT_NAMES = frozenset({"The", "Senate", "President", "Trump", "Will", "Donald", "Judiciary"})

_EO_RE = re.compile(r"\bexecutive orders?\b", re.I)
_EO_COUNT_RE = re.compile(r"\bhow many\b[^?]*\bexecutive orders?\b", re.I)
_PROCLAMATION_RE = re.compile(r"\b(proclamation|presidential memorand(?:um|a))\b", re.I)
_RULE_RE = re.compile(
    r"\b(final rule|proposed rule|interim final rule|rulemaking|federal register|notice of proposed|"
    r"regulation(?:s)? (?:issued|published|finalized)|publish(?:es|ed)? a (?:final |proposed )?rule)\b",
    re.I,
)
_MONTHS_TEXT = "january february march april may june july august september october november december"
_MONTHS: tuple[str, ...] = tuple(str(m) for m in _MONTHS_TEXT.split())
# Words that say what KIND of document is wanted (the conditions say that) or when, never what it is about.
_STOP_TEXT = (
    "will the a an of to in on by be is are for and or with any before after as at from its it this that than "
    "more least most how many what which who when does do did has have new president us u.s. united states "
    "federal register executive order orders sign signs signed issue issues issued publish published rule "
    "rules final proposed proclamation proclamations memorandum memoranda presidential trump biden jan feb "
    "mar apr jun jul aug sep sept oct nov dec end year month week day"
)
_STOP = frozenset(_STOP_TEXT.split()) | frozenset(_MONTHS)
_WINDOW_RE = re.compile(
    r"\b(?:between|from|after|since|starting)\s+(?P<mon>[A-Z][a-z]+)\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})"
)
_IN_MONTH_RE = re.compile(r"\bin\s+(?P<mon>[A-Z][a-z]+)\s+(?P<year>\d{4})\b")


def current_congress(today: date) -> int:
    """The Congress in session on ``today``: the 1st began in 1789, each lasts two years from Jan 3 of an odd year."""
    year = today.year if not (today.year % 2 == 1 and today < date(today.year, 1, 3)) else today.year - 1
    return (year - 1789) // 2 + 1


@dataclass(frozen=True)
class CongressQuery:
    congress: int
    bills: tuple[tuple[str, int], ...] = ()
    nominee: str | None = None


@dataclass(frozen=True)
class FederalRegisterQuery:
    kind: str  # "executive_order" | "presidential" | "rule"
    terms: str
    count_since: date | None = None


def _bill_type(prefix: str) -> str | None:
    compact = prefix.replace(" ", "")
    for pattern, code in _BILL_TYPES:
        if re.fullmatch(pattern.replace(r"\s?", ""), compact):
            return code
    return None


def classify_congress(title: str, criteria: str = "", *, today: date) -> CongressQuery | None:
    """Bills named by number, or a Senate nomination of a named person; None for anything else."""
    text = f"{title}\n{criteria}"
    bills: list[tuple[str, int]] = []
    for m in _BILL_RE.finditer(text):
        code = _bill_type(m.group("prefix"))
        if code is None:
            continue
        if code == "s" and not re.search(r"\b(bill|act|senate|congress|pass|law|vote)\b", text, re.I):
            continue  # a bare "S. 5" outside a legislative question is an abbreviation, not a bill
        key = (code, int(m.group("number")))
        if key not in bills:
            bills.append(key)
    nominee = None
    if _NOMINATION_RE.search(title) and (_SENATE_RE.search(text) or re.search(r"\bconfirm", title, re.I)):
        for rx in _NAME_PATTERNS:
            m = rx.search(title)
            if m:
                words = [w for w in m.group("name").split() if w not in _NOT_NAMES]
                if len(words) >= 2:
                    nominee = " ".join(words)
                    break
    if not bills and nominee is None:
        return None
    return CongressQuery(congress=current_congress(today), bills=tuple(bills[:3]), nominee=nominee)


def _window_start(title: str) -> date | None:
    m = _WINDOW_RE.search(title)
    if m and m.group("mon").lower() in _MONTHS:
        return date(int(m.group("year")), _MONTHS.index(m.group("mon").lower()) + 1, int(m.group("day")))
    m = _IN_MONTH_RE.search(title)
    if m and m.group("mon").lower() in _MONTHS:
        return date(int(m.group("year")), _MONTHS.index(m.group("mon").lower()) + 1, 1)
    return None


def _search_terms(title: str) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z\-']+", title)
    kept = [w for w in words if w.lower() not in _STOP and (len(w) > 2 or w.isupper())]
    return " ".join(kept[:6])


def classify_federal_register(title: str, criteria: str = "") -> FederalRegisterQuery | None:
    """Executive orders, proclamations/memoranda or agency rules; None for anything else."""
    if _EO_RE.search(title):
        if _EO_COUNT_RE.search(title):
            return FederalRegisterQuery(kind="executive_order", terms="", count_since=_window_start(title))
        return FederalRegisterQuery(kind="executive_order", terms=_search_terms(title))
    if _PROCLAMATION_RE.search(title):
        return FederalRegisterQuery(kind="presidential", terms=_search_terms(title))
    if _RULE_RE.search(title) or _RULE_RE.search(criteria):
        return FederalRegisterQuery(kind="rule", terms=_search_terms(title))
    return None


# ------------------------------------------------------------------------------------------- HTTP


class GovHttp(Protocol):
    async def get_json(self, url: str, params: dict[str, Any] | list[tuple[str, str]] | None = None) -> Any: ...


class GovFetchError(Exception):
    """A non-200 or oversized response; the provider turns it into an empty section."""


class AiohttpGovHttp:
    """The production seam: one aiohttp session with the project User-Agent and the optional key header."""

    def __init__(self, session: Any, headers: dict[str, str] | None = None) -> None:
        self._session = session
        self._headers = headers or {}

    async def get_json(self, url: str, params: dict[str, Any] | list[tuple[str, str]] | None = None) -> Any:
        async with self._session.get(url, params=params, headers=self._headers) as resp:
            if resp.status != 200:
                raise GovFetchError(f"HTTP {resp.status}")
            body = await read_body_capped(resp, max_bytes=MAX_BODY_BYTES, label=url)
        if body is None:
            raise GovFetchError("oversized body")
        return json.loads(body)


def _log(question: MetaculusQuestion, provider: str, status: str, reason: str) -> None:
    """``US_GOV_SOURCE: question=<id> provider=<name> status=<word> reason=<word>``: no values, no keys."""
    logger.info(
        "US_GOV_SOURCE: question=%s provider=%s status=%s reason=%s",
        getattr(question, "id_of_question", None),
        provider,
        status,
        reason,
    )


# ------------------------------------------------------------------------------------- Congress.gov


def _action_lines(actions: list[dict[str, Any]]) -> list[str]:
    dated = sorted(
        (a for a in actions if isinstance(a, dict) and a.get("actionDate")),
        key=lambda a: str(a.get("actionDate")),
        reverse=True,
    )
    return [f"  - {a['actionDate']}: {str(a.get('text', '')).strip()[:300]}" for a in dated[:MAX_ACTIONS]]


async def fetch_bill(http: GovHttp, congress: int, bill_type: str, number: int) -> str:
    base = f"{CONGRESS_API_BASE}/bill/{congress}/{bill_type}/{number}"
    bill = (await http.get_json(base, {"format": "json"})).get("bill") or {}
    actions = (await http.get_json(f"{base}/actions", {"format": "json", "limit": "50"})).get("actions") or []
    latest = bill.get("latestAction") or {}
    label = f"{bill_type.upper()} {number} ({congress}th Congress)"
    lines = [
        f"- **{label}**: {bill.get('title', 'untitled')}",
        f"  - Introduced {bill.get('introducedDate', 'n/a')}; latest action {latest.get('actionDate', 'n/a')}: "
        f"{str(latest.get('text', 'n/a'))[:300]}",
        f"  - Action history (newest first, {min(len(actions), MAX_ACTIONS)} of {len(actions)}):",
        *_action_lines(actions),
    ]
    return "\n".join(lines)


def _name_matches(nominee: str, description: str) -> bool:
    tokens = [t.lower() for t in nominee.replace(".", " ").split() if len(t) > 1]
    desc = description.lower()
    return bool(tokens) and all(re.search(rf"\b{re.escape(t)}\b", desc) for t in tokens)


async def fetch_nominations(http: GovHttp, congress: int, nominee: str) -> str:
    listing = await http.get_json(
        f"{CONGRESS_API_BASE}/nomination/{congress}",
        {"format": "json", "limit": str(NOMINATION_LIST_LIMIT), "sort": "updateDate desc"},
    )
    matched = [
        n
        for n in (listing.get("nominations") or [])
        if isinstance(n, dict) and _name_matches(nominee, str(n.get("description", "")))
    ][:MAX_NOMINATIONS]
    if not matched:
        return ""
    blocks = []
    for n in matched:
        number = n.get("number")
        actions = (
            await http.get_json(f"{CONGRESS_API_BASE}/nomination/{congress}/{number}/actions", {"format": "json"})
        ).get("actions") or []
        latest = n.get("latestAction") or {}
        blocks.append(
            "\n".join(
                [
                    f"- **PN{number}** ({congress}th Congress): {str(n.get('description', ''))[:300]}",
                    f"  - Received {n.get('receivedDate', 'n/a')}; latest action {latest.get('actionDate', 'n/a')}: "
                    f"{str(latest.get('text', 'n/a'))[:300]}",
                    "  - Action history (newest first):",
                    *_action_lines(actions),
                ]
            )
        )
    return "\n".join(blocks)


async def gather_congress(q: CongressQuery, http: GovHttp) -> str:
    parts = []
    for bill_type, number in q.bills:
        try:
            parts.append(await fetch_bill(http, q.congress, bill_type, number))
        except (GovFetchError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.info("US_GOV_SOURCE bill lookup failed: %s %s %s", bill_type, number, type(exc).__name__)
    if q.nominee:
        try:
            block = await fetch_nominations(http, q.congress, q.nominee)
        except (GovFetchError, ValueError, KeyError, TypeError, AttributeError) as exc:
            logger.info("US_GOV_SOURCE nomination lookup failed: %s", type(exc).__name__)
            block = ""
        if block:
            parts.append(block)
    if not parts:
        return ""
    return (
        "Source: Congress.gov API (Library of Congress). Dated actions are the record; a scheduled or "
        "announced step is not done until an action line shows it.\n" + "\n".join(parts)
    )


def congress_gov_provider(is_benchmarking: bool = False) -> ResearchCallable:
    """Bill actions / nomination records for questions that name them; ``""`` otherwise or without a key."""

    async def _fetch(question: MetaculusQuestion) -> str:
        if is_benchmarking:
            return ""  # today's record would leak the outcome into a replay
        q = classify_congress(
            question.question_text or "", question.resolution_criteria or "", today=datetime.now(UTC).date()
        )
        if q is None:
            return ""
        key = os.getenv(CONGRESS_API_KEY_ENV, "").strip()
        if not key:
            _log(question, "congress_gov", "skipped", "no_key")
            return ""
        headers = {"User-Agent": PROJECT_USER_AGENT, "X-Api-Key": key}
        try:
            async with asyncio.timeout(US_GOV_TIMEOUT_S):
                async with build_session(timeout_s=US_GOV_TIMEOUT_S, headers=headers) as session:
                    block = await gather_congress(q, AiohttpGovHttp(session))
        except TimeoutError:
            _log(question, "congress_gov", "error", "timeout")
            return ""
        _log(question, "congress_gov", "ok" if block else "empty", "classified")
        return block

    return _fetch


# --------------------------------------------------------------------------------- Federal Register

_DOC_FIELDS = (
    "title",
    "type",
    "document_number",
    "publication_date",
    "signing_date",
    "executive_order_number",
    "html_url",
    "abstract",
)


def _fr_params(q: FederalRegisterQuery, *, per_page: int, since: date | None = None) -> list[tuple[str, str]]:
    params: list[tuple[str, str]] = [("per_page", str(per_page)), ("order", "newest")]
    params += [("fields[]", f) for f in _DOC_FIELDS]
    if q.terms:
        params.append(("conditions[term]", q.terms))
    if q.kind == "executive_order":
        params += [("conditions[type][]", "PRESDOCU"), ("conditions[presidential_document_type][]", "executive_order")]
    elif q.kind == "presidential":
        params.append(("conditions[type][]", "PRESDOCU"))
    else:
        params += [("conditions[type][]", "RULE"), ("conditions[type][]", "PRORULE")]
    if since is not None:
        params.append(("conditions[signing_date][gte]", since.isoformat()))
    return params


def _doc_line(d: dict[str, Any]) -> str:
    eo = f" EO {d['executive_order_number']}" if d.get("executive_order_number") else ""
    signed = f", signed {d['signing_date']}" if d.get("signing_date") else ""
    return (
        f"- {d.get('publication_date', 'n/a')} [{d.get('type', '?')}{eo}{signed}] {str(d.get('title', ''))[:250]} "
        f"({d.get('html_url', '')})"
    )


async def gather_federal_register(q: FederalRegisterQuery, http: GovHttp) -> str:
    lines = ["Source: Federal Register API (Office of the Federal Register). Publication follows signing by days."]
    if q.count_since is not None:
        counted = await http.get_json(FEDERAL_REGISTER_API, _fr_params(q, per_page=1, since=q.count_since))
        lines.append(
            f"- Executive orders signed since {q.count_since.isoformat()} and published so far: "
            f"{int(counted.get('count', 0))} (orders signed in the last days may not be published yet)"
        )
    found = await http.get_json(FEDERAL_REGISTER_API, _fr_params(q, per_page=MAX_DOCUMENTS))
    docs = [d for d in (found.get("results") or []) if isinstance(d, dict)]
    if not docs and q.count_since is None:
        return ""
    lines.append(f"- Newest matching documents ({len(docs)} of {int(found.get('count', 0))}):")
    lines += [f"  {_doc_line(d)}" for d in docs]
    return "\n".join(lines)


def federal_register_provider(is_benchmarking: bool = False) -> ResearchCallable:
    """Executive orders, presidential documents and agency rules for questions about them; ``""`` otherwise."""

    async def _fetch(question: MetaculusQuestion) -> str:
        if is_benchmarking:
            return ""
        q = classify_federal_register(question.question_text or "", question.resolution_criteria or "")
        if q is None:
            return ""
        try:
            async with asyncio.timeout(US_GOV_TIMEOUT_S):
                async with build_session(timeout_s=US_GOV_TIMEOUT_S, headers={"User-Agent": PROJECT_USER_AGENT}) as s:
                    block = await gather_federal_register(q, AiohttpGovHttp(s))
        except TimeoutError:
            _log(question, "federal_register", "error", "timeout")
            return ""
        except (GovFetchError, ValueError, KeyError, TypeError, AttributeError) as exc:
            _log(question, "federal_register", "error", type(exc).__name__)
            return ""
        _log(question, "federal_register", "ok" if block else "empty", q.kind)
        return block

    return _fetch


__all__ = [
    "CONGRESS_API_KEY_ENV",
    "CONGRESS_SECTION_HEADER",
    "FEDERAL_REGISTER_SECTION_HEADER",
    "US_GOV_SOURCES_ENABLED_ENV",
    "AiohttpGovHttp",
    "CongressQuery",
    "FederalRegisterQuery",
    "GovFetchError",
    "classify_congress",
    "classify_federal_register",
    "congress_gov_provider",
    "current_congress",
    "federal_register_provider",
    "gather_congress",
    "gather_federal_register",
]
