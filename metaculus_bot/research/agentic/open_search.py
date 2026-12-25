"""Keyless search for the research loop: GDELT for news, Wikipedia for background.

This fork may not hold an Exa key (``cli._assert_no_paid_fallback_keys`` refuses to start with one), and the AskNews
grant can be missing or spent. Without these two the loop was offered search tools that could only fail.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import aiohttp

from metaculus_bot.constants import PROJECT_USER_AGENT
from metaculus_bot.research.agentic.types import ToolOutcome
from metaculus_bot.research.http_fetch import build_session, read_body_capped

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
WIKIPEDIA_URL = "https://en.wikipedia.org/w/api.php"
_HTTP_TIMEOUT_S = 20.0
_MAX_BODY_BYTES = 2 * 1024 * 1024
_MAX_RESULTS = 8
# GDELT asks for at most one request every five seconds and answers faster ones with a plain-text notice.
_GDELT_SPACING_S = 6.0
_GDELT_ATTEMPTS = 2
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
_gdelt_lock = asyncio.Lock()


class OpenSearchError(Exception):
    """A non-200, oversized or non-JSON answer from a search host."""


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


def gdelt_terms(query: str) -> str:
    words = [word for word in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", query) if word.lower() not in _STOP_WORDS]
    return " ".join(dict.fromkeys(words[:_GDELT_MAX_WORDS]))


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
        try:
            payload = await _get_json(GDELT_URL, params)
            return list(payload.get("articles") or []) if isinstance(payload, dict) else []
        except (OpenSearchError, aiohttp.ClientError, TimeoutError):
            if attempt == _GDELT_ATTEMPTS:
                raise
        finally:
            await asyncio.sleep(_GDELT_SPACING_S)
    return []


async def search_news_open(query: str) -> ToolOutcome:
    """Headlines from the last month, newest coverage first by GDELT's relevance and recency blend."""
    terms = gdelt_terms(query)
    if not terms:
        return ToolOutcome(content_markdown="Give at least one specific word to search for.", status="error")
    try:
        async with _gdelt_lock:
            articles = await _gdelt_articles(terms)
    except (OpenSearchError, aiohttp.ClientError, TimeoutError) as exc:
        return _failed("GDELT news search", exc)
    if not articles:
        return ToolOutcome(content_markdown=f"No articles matched '{terms}'. Try fewer words.", status="empty")
    lines = [
        f"- {article.get('title', 'Untitled')} ({article.get('domain', '?')}, {str(article.get('seendate', ''))[:8]})\n"
        f"  {article.get('url', '')}"
        for article in articles
    ]
    return ToolOutcome(content_markdown="\n".join([f"Searched for: {terms}", *lines]), method="gdelt")


async def search_wikipedia(query: str) -> ToolOutcome:
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": str(_MAX_RESULTS),
        "format": "json",
        "formatversion": "2",
    }
    try:
        payload = await _get_json(WIKIPEDIA_URL, params)
    except (OpenSearchError, aiohttp.ClientError, TimeoutError) as exc:
        return _failed("Wikipedia search", exc)
    hits = (payload.get("query") or {}).get("search") or [] if isinstance(payload, dict) else []
    if not hits:
        return ToolOutcome(content_markdown="No Wikipedia articles matched.", status="empty")
    lines = [
        f"- {hit['title']} (edited {str(hit.get('timestamp', ''))[:10]})\n"
        f"  https://en.wikipedia.org/wiki/{str(hit['title']).replace(' ', '_')}\n"
        f"  {re.sub(r'<[^>]+>', '', str(hit.get('snippet', '')))}"
        for hit in hits
    ]
    return ToolOutcome(content_markdown="\n".join(lines), method="wikipedia")
