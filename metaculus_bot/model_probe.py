"""Startup probe: does the donated OpenRouter key actually serve each model the tiers call? (E7 gate.)

E7: "check the donated key serves haiku-5.5". A model the key does not serve fails every call it is in, and a
tier whose members all fail drops to FLOOR, so the probe runs once at startup, before any question:

* one minimal completion per model (16 output tokens, low effort, ``provider.only`` the model's vendor and no
  fallbacks, exactly the route a real call takes), costing a fraction of a cent per model;
* ``served`` (200), ``not_served`` (400/403/404 naming the model, the endpoint or the key's allow-list), or
  ``unknown`` (network failure, 5xx, 429, 402): an unknown result never swaps a model, since a flaky read must
  not silently downgrade the roster;
* every ``not_served`` model is swapped out of every tier by ``tier_profiles.rebuild_tier_profiles`` (haiku
  and terra become luna, same price class), the run logs ``MODEL_PROBE_FALLBACK`` and counts one alertable
  event, so the run goes red and the forecast loop opens an alert issue.

Results are cached for ``MODEL_PROBE_TTL_S`` in the private forecast cache (``$FORECAST_CACHE_DIR``), so the
forecast loop's many short bot runs probe about once a day. The cache holds model slugs and statuses only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx

from metaculus_bot.constants import (
    FORECAST_CACHE_DIR_ENV,
    OAI_ANTH_OPENROUTER_KEY_ENV,
    TOURNAMENT_ID,
    TOURNAMENT_SLUG_ENV,
)
from metaculus_bot.llm_configs import PROBE_FALLBACK_MODEL
from metaculus_bot.tier_profiles import rebuild_tier_profiles, tier_models

logger = logging.getLogger(__name__)

ProbeStatus = Literal["served", "not_served", "unknown"]
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_PROBE_ENABLED_ENV = "MODEL_PROBE_ENABLED"
MODEL_PROBE_TTL_S = 24 * 3600
MODEL_PROBE_TIMEOUT_S = 30.0
_NOT_SERVED_STATUSES = frozenset({400, 403, 404})
_NOT_SERVED_HINTS = (
    "not a valid model",
    "no endpoints",
    "not allowed",
    "not available",
    "not found",
    "does not exist",
    "model_not_found",
    "is not enabled",
    "no allowed providers",
)

Poster = Callable[[str, Mapping[str, Any], Mapping[str, str], float], tuple[int, str]]


def default_poster(url: str, body: Mapping[str, Any], headers: Mapping[str, str], timeout_s: float) -> tuple[int, str]:
    response = httpx.post(url, json=dict(body), headers=dict(headers), timeout=timeout_s)
    return response.status_code, response.text[:2000]


@dataclass(frozen=True)
class ProbeResult:
    model: str
    status: ProbeStatus
    http_status: int | None = None
    fallback: str | None = None


def _probe_body(model: str) -> dict[str, Any]:
    vendor = model.split("/", 1)[0]
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "max_tokens": 16,
        "reasoning": {"effort": "low"},
        "provider": {"only": [vendor], "allow_fallbacks": False},
    }


def classify_response(http_status: int, text: str) -> ProbeStatus:
    if http_status == 200:
        return "served"
    lowered = text.lower()
    if http_status in _NOT_SERVED_STATUSES and (http_status == 404 or any(h in lowered for h in _NOT_SERVED_HINTS)):
        return "not_served"
    return "unknown"


def probe_model(model: str, *, api_key: str, poster: Poster = default_poster) -> ProbeResult:
    model = model.removeprefix("openrouter/")
    try:
        http_status, text = poster(
            OPENROUTER_CHAT_URL,
            _probe_body(model),
            {"Authorization": f"Bearer {api_key}"},
            MODEL_PROBE_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001  # HARNESS-SCAN-EXEMPT-broad-except: a failed probe is "unknown", never a swap
        logger.warning("MODEL_PROBE_ERROR: model=%s error=%s", model, type(exc).__name__)
        return ProbeResult(model=model, status="unknown")
    status = classify_response(http_status, text)
    fallback = PROBE_FALLBACK_MODEL.get(model) if status == "not_served" else None
    return ProbeResult(model=model, status=status, http_status=http_status, fallback=fallback)


def _cache_path() -> Path | None:
    raw = os.getenv(FORECAST_CACHE_DIR_ENV, "").strip()
    return Path(raw) / "model_probe.json" if raw else None


def cache_binding(api_key: str | None, season: str | None = None) -> str:
    """QA5 N-19: what a cached probe result is valid for: a non-secret fingerprint of the key and the season.

    The fingerprint is a 12-hex-digit SHA-256 prefix (never the key). A rotated key or a new season's slug reads
    a different binding, so the cache is ignored and the models are probed again.
    """
    digest = hashlib.sha256(api_key.encode()).hexdigest()[:12] if api_key else "nokey"
    season = season if season is not None else (os.getenv(TOURNAMENT_SLUG_ENV, "").strip() or TOURNAMENT_ID)
    return f"key={digest};season={season}"


def _read_cache(path: Path | None, now: float, binding: str = "") -> dict[str, ProbeStatus]:
    if path is None or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or now - float(data.get("checked_at", 0)) > MODEL_PROBE_TTL_S:
        return {}
    if data.get("binding") != binding:
        return {}  # QA5 N-19: probed with another key or for another season
    statuses = data.get("statuses", {})
    return {str(k): v for k, v in statuses.items() if v in ("served", "not_served")}


def _write_cache(path: Path | None, results: Iterable[ProbeResult], now: float, binding: str = "") -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        statuses = {r.model: r.status for r in results if r.status != "unknown"}
        payload = {"checked_at": now, "binding": binding, "statuses": statuses}
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    except OSError as exc:
        logger.warning("MODEL_PROBE_CACHE_WRITE_FAILED: error=%s", type(exc).__name__)


def probe_models(
    models: Iterable[str],
    *,
    api_key: str | None,
    poster: Poster = default_poster,
    cache_path: Path | None = None,
    clock: Callable[[], float] = time.time,
    season: str | None = None,
) -> list[ProbeResult]:
    """Probe each model once (or reuse a fresh cached status for the same key and season). Never raises."""
    now = clock()
    binding = cache_binding(api_key, season)
    cached = _read_cache(cache_path, now, binding)
    results: list[ProbeResult] = []
    for model in dict.fromkeys(m.removeprefix("openrouter/") for m in models):
        if model in cached:
            status = cached[model]
            fallback = PROBE_FALLBACK_MODEL.get(model) if status == "not_served" else None
            results.append(ProbeResult(model=model, status=status, fallback=fallback))
        elif not api_key:
            results.append(ProbeResult(model=model, status="unknown"))
        else:
            results.append(probe_model(model, api_key=api_key, poster=poster))
    _write_cache(cache_path, results, now, binding)
    return results


@dataclass
class ProbeOutcome:
    results: list[ProbeResult]
    unserved: list[str]

    @property
    def fallbacks_applied(self) -> int:
        return len(self.unserved)


_LAST: list[ProbeOutcome] = []


def reset_probe_state() -> None:
    """Forget the last probe (tests; a run starts clean because it runs the probe before any question)."""
    _LAST.clear()


def last_probe_fallbacks() -> int:
    """Alertable count for cli: models swapped out at startup this run."""
    return _LAST[0].fallbacks_applied if _LAST else 0


def run_startup_probe(*, poster: Poster | None = None, cache_path: Path | None = None) -> ProbeOutcome:
    """Probe every tier model, swap the unserved ones out of the tiers, log, and remember the count for alerts."""
    _LAST.clear()
    if os.getenv(MODEL_PROBE_ENABLED_ENV, "true").strip().lower() in ("0", "false", "no", "off"):
        outcome = ProbeOutcome(results=[], unserved=[])
        _LAST.append(outcome)
        return outcome
    results = probe_models(
        tier_models(),
        api_key=os.getenv(OAI_ANTH_OPENROUTER_KEY_ENV),
        poster=poster or default_poster,
        cache_path=cache_path if cache_path is not None else _cache_path(),
    )
    unserved = [r.model for r in results if r.status == "not_served"]
    for r in results:
        logger.info("MODEL_PROBE: model=%s status=%s", r.model, r.status)
        if r.status == "not_served":
            logger.error("MODEL_PROBE_FALLBACK: model=%s fallback=%s", r.model, r.fallback or "luna")
    if unserved:
        rebuild_tier_profiles(unserved)
    outcome = ProbeOutcome(results=results, unserved=unserved)
    _LAST.append(outcome)
    return outcome
