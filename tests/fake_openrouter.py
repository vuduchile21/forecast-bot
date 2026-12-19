"""A loopback OpenAI-compatible chat endpoint that bills each call (``usage.cost``), for the transport-guard tests.

litellm talks real HTTP to it (``api_base``), so the guard sees genuine litellm responses and their usage blocks.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


@dataclass
class FakeOpenRouter:
    cost_per_call: float = 0.03
    requests: list[dict[str, Any]] = field(default_factory=list)
    auth: list[str] = field(default_factory=list)
    base: str = ""


def _handler(fake: FakeOpenRouter) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            fake.requests.append(body)
            fake.auth.append(self.headers.get("Authorization", ""))
            usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": fake.cost_per_call}
            payload = {
                "id": f"gen-{len(fake.requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": body.get("model", "m"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": usage,
            }
            raw = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - silence the access log
            return

    return Handler


@pytest.fixture
def fake_openrouter() -> Iterator[FakeOpenRouter]:
    fake = FakeOpenRouter()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fake))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
