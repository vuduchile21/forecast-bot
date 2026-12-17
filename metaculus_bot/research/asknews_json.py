"""Route asknews_sdk's JSON encoding and decoding through the standard library instead of orjson.

asknews_sdk hard-depends on orjson and calls ``orjson.loads`` on every API response body and
``orjson.dumps`` on every request body (``asknews_sdk.utils.serialize`` / ``deserialize``, bound
by name into ``asknews_sdk.response`` and ``asknews_sdk.client``). orjson has four advisories
with no fixed release (PYSEC-2026-4403..4406: a key-cache hash collision in ``loads``, a
use-after-free on a released memoryview in ``loads``, two heap overflows in ``dumps``). AskNews
is the one place this bot decodes JSON through orjson, and the response bodies carry
third-party news content, so the decoder is rebound here rather than waived as unreachable.

The bot's AskNews traffic is ``search_news`` GETs: small JSON bodies, where orjson's speed buys
nothing. ``install`` is idempotent and runs at import of every module that imports asknews_sdk.
osv-scanner.toml waives the four advisories on the strength of this module; remove both when
orjson ships a fixed release (``uv lock --upgrade-package orjson``).
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any
from uuid import UUID

import asknews_sdk.client
import asknews_sdk.response


def _default(value: object) -> str:
    """The non-JSON types orjson encodes natively and an AskNews request body could carry."""
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Type is not JSON serializable: {type(value).__name__}")


def serialize(data: Any) -> bytes:
    """``orjson.dumps``'s contract: compact UTF-8 bytes."""
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False, default=_default).encode()


def deserialize(data: bytes) -> Any:
    """``orjson.loads``'s contract for the bytes asknews_sdk hands it."""
    return json.loads(data)


def install() -> None:
    """Rebind the names asknews_sdk calls, in the module namespaces that look them up at call time."""
    asknews_sdk.client.__dict__["serialize"] = serialize
    asknews_sdk.response.__dict__["deserialize"] = deserialize
