"""Polite HTTP for the harness: per-host pacing, retries, an on-disk cache, and an offline transport.

Every network read in the harness goes through ``Http.get``. Tests swap in ``FixtureTransport``,
so nothing in the test suite touches the network.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

logger = logging.getLogger(__name__)

# Generic client name on purpose (no personal contact details in requests).
USER_AGENT = "g2-backtest-harness/1.0 (+https://github.com)"

# Minimum seconds between request STARTS, per host. Default 1 req/s.
DEFAULT_MIN_INTERVAL = 1.0
HOST_MIN_INTERVAL: dict[str, float] = {
    # Launch Library 2: 15 requests/hour anonymous (UNVERIFIED official figure; 03b section 0).
    "ll.thespacedevs.com": 245.0,
    # Nominatim usage policy: at most 1 req/s.
    "nominatim.openstreetmap.org": 1.1,
}


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status} for {redact(url)}: {body[:200]}")
        self.status = status
        self.url = redact(url)


@dataclass
class Response:
    status: int
    text: str
    headers: dict[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        return json.loads(self.text)


Transport = Callable[[str, dict[str, Any] | None, dict[str, str]], Response]


def requests_transport(timeout: float = 60.0) -> Transport:
    import requests

    session = requests.Session()

    def _get(url: str, params: dict[str, Any] | None, headers: dict[str, str]) -> Response:
        r = session.get(url, params=params, headers=headers, timeout=timeout)
        return Response(r.status_code, r.text, dict(r.headers))

    return _get


_SECRET_PARAMS = {"api_key", "token", "key"}


def redact(url: str) -> str:
    """Drop secret query values from a URL before it is logged or put in an error message."""
    return re.sub(r"([?&](?:%s)=)[^&]*" % "|".join(_SECRET_PARAMS), r"\1***", url)


def full_url(url: str, params: dict[str, Any] | None) -> str:
    if not params:
        return url
    return f"{url}{'&' if '?' in url else '?'}{urlencode(sorted((k, str(v)) for k, v in params.items()))}"


class Http:
    """GET with pacing (per host), retry on 429/5xx/network errors, and an optional JSON cache.

    ``cache_dir``: responses are stored as ``<sha1(url)>.json`` with the URL and fetch time, so a
    re-run reads them without a request. ``cacheable(url, params)`` lets the caller refuse caching
    of windows that are still filling (data near "now").
    """

    def __init__(
        self,
        transport: Transport | None = None,
        *,
        cache_dir: Path | None = None,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        host_intervals: dict[str, float] | None = None,
        max_retries: int = 3,
        backoff: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        offline: bool = False,
    ):
        self.transport = transport
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.host_intervals = dict(HOST_MIN_INTERVAL if host_intervals is None else host_intervals)
        self.max_retries = max_retries
        self.backoff = backoff
        self.sleep = sleep
        self.clock = clock
        self.offline = offline
        self._last_start: dict[str, float] = {}
        self.n_requests = 0
        self.n_cache_hits = 0
        self.request_log: list[tuple[float, str]] = []  # (clock, url) of every network request start

    # -- cache ----------------------------------------------------------------------------------
    def _cache_path(self, key: str) -> Path | None:
        if not self.cache_dir:
            return None
        return self.cache_dir / f"{hashlib.sha1(key.encode()).hexdigest()}.json"

    def _cache_read(self, key: str) -> Response | None:
        p = self._cache_path(key)
        if p and p.is_file():
            d = json.loads(p.read_text())
            self.n_cache_hits += 1
            return Response(d["status"], d["text"], d.get("headers", {}))
        return None

    def _cache_write(self, key: str, resp: Response) -> None:
        p = self._cache_path(key)
        if p:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"url": key, "fetched_at": time.time(), "status": resp.status, "text": resp.text})
            )
            tmp.replace(p)

    def cache_get_json(self, key: str) -> Any | None:
        """A JSON value stored under ``key`` by ``cache_put_json`` (or None)."""
        hit = self._cache_read(key)
        return json.loads(hit.text) if hit is not None else None

    def cache_put_json(self, key: str, value: Any) -> None:
        """QA5 N-15: store a value the CALLER built (e.g. sanitized records), never a raw response."""
        self._cache_write(key, Response(200, json.dumps(value)))

    # -- pacing ---------------------------------------------------------------------------------
    def _pace(self, host: str) -> None:
        interval = self.host_intervals.get(host, self.min_interval)
        last = self._last_start.get(host)
        if last is not None:
            wait = last + interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last_start[host] = self.clock()

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        *,
        headers: dict[str, str] | None = None,
        cache: bool = True,
        cache_key_extra: str = "",
    ) -> Response:
        key = full_url(url, params) + cache_key_extra
        if cache:
            hit = self._cache_read(key)
            if hit is not None:
                return hit
        if self.offline or self.transport is None:
            raise HttpError(0, key, "offline and not cached")
        hdrs = {"User-Agent": USER_AGENT, "Accept": "application/json, text/csv, */*"}
        hdrs.update(headers or {})
        host = urlparse(url).netloc
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            self._pace(host)
            self.n_requests += 1
            self.request_log.append((self.clock(), redact(key)))
            try:
                resp = self.transport(url, params, hdrs)
            except HttpError:
                raise
            except Exception as exc:  # network error
                last_exc = exc
                logger.warning("network error on %s (attempt %d): %s", redact(key), attempt + 1, exc)
                self.sleep(self.backoff * (attempt + 1))
                continue
            if resp.status == 429 or resp.status >= 500:
                ra = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
                try:
                    delay = float(ra) if ra else self.backoff * (attempt + 1)
                except ValueError:
                    delay = self.backoff * (attempt + 1)
                logger.warning("HTTP %d on %s, retry in %.0fs", resp.status, redact(key), delay)
                last_exc = HttpError(resp.status, key, resp.text)
                self.sleep(delay)
                continue
            if resp.status >= 400:
                raise HttpError(resp.status, key, resp.text)
            if cache:
                self._cache_write(key, resp)
            return resp
        raise last_exc or HttpError(0, key, "retries exhausted")

    def cached_call(self, key: str, fn: Callable[[], Any]) -> Any:
        """Cache the JSON-able result of a non-HTTP fetch (a client library such as yfinance) like a GET."""
        hit = self._cache_read(key)
        if hit is not None:
            return json.loads(hit.text)
        if self.offline or self.transport is None:
            raise HttpError(0, key, "offline and not cached")
        host = key.split(":", 1)[0]
        self._pace(host)
        self.n_requests += 1
        self.request_log.append((self.clock(), redact(key)))
        out = fn()
        self._cache_write(key, Response(200, json.dumps(out)))
        return out


class FixtureTransport:
    """Offline transport: maps a URL (prefix match on the full URL with params) to a canned response."""

    def __init__(self, routes: list[tuple[str, Response | Callable[[str], Response]]] | None = None):
        self.routes = list(routes or [])
        self.calls: list[str] = []

    def add(self, prefix: str, resp: Response | Callable[[str], Response]) -> None:
        self.routes.append((prefix, resp))

    def __call__(self, url: str, params: dict[str, Any] | None, headers: dict[str, str]) -> Response:
        u = full_url(url, params)
        self.calls.append(u)
        for prefix, resp in self.routes:
            if u.startswith(prefix):
                return resp if isinstance(resp, Response) else resp(u)
        return Response(404, "not found")
