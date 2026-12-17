"""AskNews bodies are encoded and decoded by stdlib json, never orjson (metaculus_bot.research.asknews_json)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import asknews_sdk.client
import orjson
import pytest
from asknews_sdk.response import APIResponse

from metaculus_bot.research import providers  # noqa: F401  # importing the provider installs the rebinding


def _refuse(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("orjson was called on an AskNews body")


@pytest.fixture
def orjson_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(orjson, "loads", _refuse)
    monkeypatch.setattr(orjson, "dumps", _refuse)


@pytest.mark.usefixtures("orjson_refused")
def test_a_response_body_decodes_without_orjson() -> None:
    body = '{"as_string":"x","as_dicts":[{"title":"Ünïcode","entities":{"GPE":["Paris"]}}]}'.encode()
    response = APIResponse(
        request=None,  # pyright: ignore[reportArgumentType]  # ty: ignore[invalid-argument-type]
        status_code=200,
        headers={"content-type": "application/json"},
        body=body,
    )
    assert response.content == {"as_string": "x", "as_dicts": [{"title": "Ünïcode", "entities": {"GPE": ["Paris"]}}]}


@pytest.mark.usefixtures("orjson_refused")
def test_a_request_body_encodes_without_orjson_to_orjsons_bytes() -> None:
    payload = {"query": "é", "n": [1, 2.5], "when": datetime(2026, 1, 2, tzinfo=UTC)}
    # The global build_api_request looks up for every request body.
    assert (
        asknews_sdk.client.__dict__["serialize"](payload)
        == b'{"query":"\xc3\xa9","n":[1,2.5],"when":"2026-01-02T00:00:00+00:00"}'
    )
