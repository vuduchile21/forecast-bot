"""Keyless search for the research loop: GDELT for news, Wikipedia for background.

GDELT refuses many requests from shared addresses, so a news search that gets nothing there falls back to Wikipedia's
daily Current Events pages, which link the original coverage.

This fork may not hold an Exa key (``cli._assert_no_paid_fallback_keys`` refuses to start with one), and the AskNews
grant can be missing or spent. Without these two the loop was offered search tools that could only fail.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
from typing import Any
from urllib.parse import quote

import aiohttp

from metaculus_bot.constants import PROJECT_USER_AGENT
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.http_fetch import build_session, read_body_capped

logger = logging.getLogger(__name__)

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
WIKIPEDIA_URL = "https://en.wikipedia.org/w/api.php"
_HTTP_TIMEOUT_S = 20.0
_MAX_BODY_BYTES = 2 * 1024 * 1024
_MAX_RESULTS = 8
# GDELT asks for at most one request every five seconds and answers faster ones with a plain-text notice.
_GDELT_SPACING_S = 6.0
_GDELT_ATTEMPTS = 2
# Waiting for a turn, both attempts included. Two fallback searches of 20 s still fit inside the tool's 90 s limit.
_GDELT_BUDGET_S = 40.0
# GDELT ANDs every word, so a sentence matches nothing: keep the few words that carry the meaning.
_GDELT_MAX_WORDS = 3
_STOP_WORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "from",
        "will",
        "what",
        "when",
        "who",
        "how",
        "does",
        "did",
        "has",
        "have",
        "are",
        "was",
        "were",
        "its",
        "into",
        "about",
        "latest",
        "recent",
        "news",
        "update",
        "updates",
        "status",
        "current",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
)


class _Turnstile:
    """Spaces requests out. Only the wait is serial: a slow answer holds nobody up."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._next_at = 0.0

    async def wait(self) -> None:
        async with self._lock:
            await asyncio.sleep(max(0.0, self._next_at - time.monotonic()))
            self._next_at = time.monotonic() + _GDELT_SPACING_S


_gdelt = _Turnstile()
_PORTAL_NAMESPACE = "100"


class OpenSearchError(Exception):
    """A non-200, oversized or non-JSON answer from a search host."""


_SEARCH_FAILURES = (OpenSearchError, aiohttp.ClientError, TimeoutError)


async def _get_json(url: str, params: dict[str, str]) -> Any:
    async with (
        build_session(timeout_s=_HTTP_TIMEOUT_S, headers={"User-Agent": PROJECT_USER_AGENT}) as session,
        session.get(url, params=params) as resp,
    ):
        if resp.status != 200:
            raise OpenSearchError(f"HTTP {resp.status}")
        body = await read_body_capped(resp, max_bytes=_MAX_BODY_BYTES, label=url)
    if body is None:
        raise OpenSearchError("oversized body")
    try:
        return json.loads(body, strict=False)
    except ValueError as exc:
        raise OpenSearchError(body[:160].decode("utf-8", errors="replace").strip() or "empty body") from exc


# GDELT rejects words under three letters, and these carry the question.
_SPELLED_OUT = {
    "US": '"united states"',
    "USA": '"united states"',
    "EU": '"european union"',
    "UK": '"united kingdom"',
    "UN": '"united nations"',
}


# Short words are kept only when capitalised (Xi, AI, F1), so a capitalised filler word needs naming.
_SHORT_FILLER = frozenset(
    [
        "an",
        "as",
        "at",
        "be",
        "by",
        "do",
        "he",
        "if",
        "in",
        "is",
        "it",
        "my",
        "no",
        "of",
        "on",
        "or",
        "so",
        "to",
        "up",
        "us",
        "we",
    ]
)


def _search_words(query: str) -> list[str]:
    """The query's distinct meaningful words, names and codes first and bare numbers last."""
    words = []
    for raw in re.findall(r"\w[\w.&\-]*", query):
        word = raw.replace(".", "") if re.fullmatch(r"(?:[^\W\d_]\.){2,}[^\W\d_]?", raw) else raw.strip(".-&")
        filler = word.lower() in _STOP_WORDS or word in {"OR", "AND", "NOT"}
        short = len(word) < 3 and (not word[:1].isupper() or (word.lower() in _SHORT_FILLER and not word.isupper()))
        if word and not filler and not short:
            words.append(word)
    return sorted(dict.fromkeys(words), key=lambda w: (w.isdigit(), not any(c.isupper() or c.isdigit() for c in w)))


def _quoted(word: str) -> str:
    """GDELT reads punctuation as syntax unless the term is a phrase."""
    return word if word.isalnum() else f'"{word}"'


def gdelt_terms(query: str) -> str:
    words = _search_words(query)
    named = [word for word in words if not word.isdigit()]
    terms: list[str] = []
    prefix = ""
    for word in named if len(named) > 1 else words:
        if word in _SPELLED_OUT:
            terms.append(_SPELLED_OUT[word])
        elif prefix:
            terms.append(f'"{prefix} {word}"')
            prefix = ""
        elif len(word) < 3:
            prefix = word
        else:
            terms.append(_quoted(word))
    return " ".join(terms[:_GDELT_MAX_WORDS])


def _failed(label: str, exc: Exception) -> ToolOutcome:
    return ToolOutcome(content_markdown=f"{label} failed: {type(exc).__name__}: {exc}", method="search", status="error")


async def _gdelt_articles(terms: str) -> list[dict[str, Any]]:
    params = {
        "query": f"{terms} sourcelang:english",
        "mode": "artlist",
        "format": "json",
        "maxrecords": str(_MAX_RESULTS),
        "sort": "hybridrel",
        "timespan": "1m",
    }
    for attempt in range(1, _GDELT_ATTEMPTS + 1):
        await _gdelt.wait()
        try:
            payload = await _get_json(GDELT_URL, params)
        except _SEARCH_FAILURES:
            if attempt == _GDELT_ATTEMPTS:
                raise
        else:
            return _dicts(payload, "articles", needs="url")
    return []


def _dicts(payload: Any, key: str, *, needs: str) -> list[dict[str, Any]]:
    """The well-formed entries of a list in an answer that may hold anything."""
    rows = payload.get(key) if isinstance(payload, dict) else None
    return [row for row in rows if isinstance(row, dict) and row.get(needs)] if isinstance(rows, list) else []


async def search_news_open(query: str) -> ToolOutcome:
    """Headlines from the last month, or Wikipedia's Current Events pages when GDELT gives none."""
    if not _search_words(query):
        return ToolOutcome(content_markdown="Give at least one specific word to search for.", status="error")
    primary = await _search_gdelt(gdelt_terms(query))
    if primary.status == "ok":
        return primary
    # Every word must match, so a specific query can find nothing where its leading name alone finds the event.
    for width in (_GDELT_MAX_WORDS, 1):
        search = _current_events_search(query, width)
        fallback = await _wikipedia(search, method="current_events", srsort="create_timestamp_desc")
        if fallback.status == "ok":
            return fallback
        if fallback.status == "error":
            break
    return primary


async def _search_gdelt(terms: str) -> ToolOutcome:
    if not terms:
        return ToolOutcome(content_markdown="Give at least one word of three letters or more.", status="empty")
    try:
        async with asyncio.timeout(_GDELT_BUDGET_S):
            articles = await _gdelt_articles(terms)
    except _SEARCH_FAILURES as exc:
        logger.warning("OPEN_NEWS_FALLBACK: gdelt=%s", type(exc).__name__)
        return _failed("GDELT news search", exc)
    if not articles:
        return ToolOutcome(content_markdown=f"No articles matched '{terms}'. Try fewer words.", status="empty")
    lines = [
        f"- {html.unescape(str(article.get('title') or 'Untitled'))} "
        f"({article.get('domain', '?')}, {str(article.get('seendate', ''))[:8]})\n  {article['url']}"
        for article in articles
    ]
    return ToolOutcome(content_markdown="\n".join([f"Searched for: {terms}", *lines]), method="gdelt")


def _current_events_search(query: str, width: int) -> str:
    words = [_SPELLED_OUT.get(word, word) for word in _search_words(query) if not word.isdigit()][:width]
    return " ".join(['intitle:"Current events"', *(words or [query])])


async def search_wikipedia(query: str) -> ToolOutcome:
    return await _wikipedia(query, method="wikipedia")


async def _wikipedia(search: str, *, method: str, **extra: str) -> ToolOutcome:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": search,
        "srlimit": str(_MAX_RESULTS),
        "format": "json",
        "formatversion": "2",
        **extra,
    }
    if method == "current_events":
        params["srnamespace"] = _PORTAL_NAMESPACE
    try:
        payload = await _get_json(WIKIPEDIA_URL, params)
    except _SEARCH_FAILURES as exc:
        return _failed("Wikipedia search", exc)
    hits = _dicts(payload.get("query") if isinstance(payload, dict) else None, "search", needs="title")
    if not hits:
        return ToolOutcome(content_markdown="No Wikipedia articles matched.", status="empty")
    lines = [
        f"- {hit['title']} (edited {str(hit.get('timestamp', ''))[:10]})\n"
        f"  https://en.wikipedia.org/wiki/{quote(str(hit['title']).replace(' ', '_'), safe='/:(),')}\n"
        f"  {html.unescape(re.sub(r'<[^>]+>', '', str(hit.get('snippet', ''))))}"
        for hit in hits
    ]
    return ToolOutcome(content_markdown="\n".join(lines), method=method)
