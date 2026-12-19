"""A stateful fake Metaculus API on a loopback port, for the loop's stdlib poll script (QA5 round 2).

Real HTTP: ``poll_open_questions._request`` talks to it through urllib, so status codes, timeouts and bodies are
the transport's own. Each test sets the posts, the bot's comments and the failures it wants, then points
``poll_open_questions.API_BASE`` at ``server.base``.
"""

from __future__ import annotations

import json
import sys
import threading
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from tests.loop_bash_harness import REPO

sys.path.insert(0, str(REPO / ".github" / "scripts"))

import poll_open_questions as poll


@dataclass
class FakeMetaculus:
    posts: dict[int, dict[str, Any]] = field(default_factory=dict)  # post id -> post JSON (GET /posts/<id>/)
    listing: dict[str, list[int]] = field(default_factory=dict)  # tournament slug -> open post ids
    tournaments: dict[str, dict[str, Any]] = field(default_factory=dict)  # slug -> project JSON
    me: dict[str, Any] | None = None  # GET /users/me (None -> 500)
    comments: list[dict[str, Any]] = field(default_factory=list)  # the bot's own comments
    # (status, stored) answers for the next comment POSTs, in turn; afterwards each POST is stored and answered 201
    comment_answers: list[tuple[int, bool]] = field(default_factory=list)
    forecasts: list[Any] = field(default_factory=list)  # bodies of POST /questions/forecast/
    fail_get: set[str] = field(default_factory=set)  # path prefixes whose GET answers 503
    calls: list[tuple[str, str]] = field(default_factory=list)
    base: str = ""

    def answer(self, method: str, path: str, query: dict[str, list[str]], body: Any) -> tuple[int, Any]:
        self.calls.append((method, path))
        if method == "GET" and any(path.startswith(p) for p in self.fail_get):
            return 503, {"detail": "unavailable"}
        if method == "GET" and path.rstrip("/") == "/users/me":
            return (200, self.me) if self.me is not None else (500, {"detail": "boom"})
        if method == "GET" and path.startswith("/projects/tournaments/"):
            slug = urllib.parse.unquote(path.split("/")[3])
            return (200, self.tournaments[slug]) if slug in self.tournaments else (404, {"detail": "not found"})
        if method == "GET" and path == "/posts/":
            slug = query.get("tournaments", [""])[0]
            ids = self.listing.get(slug, [])
            offset = int(query.get("offset", ["0"])[0])
            limit = int(query.get("limit", ["100"])[0])
            return 200, {"results": [self.posts[i] for i in ids[offset : offset + limit]]}
        if method == "GET" and path.startswith("/posts/"):
            pid = int(path.strip("/").split("/")[1])
            return (200, self.posts[pid]) if pid in self.posts else (404, {"detail": "not found"})
        if method == "GET" and path == "/comments/":
            rows = list(self.comments)
            if "post" in query:
                rows = [c for c in rows if str(c["on_post"]) == query["post"][0]]
            offset = int(query.get("offset", ["0"])[0])
            limit = int(query.get("limit", ["100"])[0])
            page = rows[offset : offset + limit]
            return 200, {"results": page, "next": "more" if offset + limit < len(rows) else None}
        if method == "POST" and path == "/comments/create/":
            status, stored = self.comment_answers.pop(0) if self.comment_answers else (201, True)
            if stored:
                self.comments.append({"on_post": body["on_post"], "text": body["text"]})
            return status, ({"id": len(self.comments)} if status < 400 else {"detail": "refused"})
        if method == "POST" and path == "/questions/forecast/":
            self.forecasts.append(body)
            return 201, {}
        return 404, {"detail": f"no route {method} {path}"}

    def comment_posts(self) -> int:
        return sum(1 for m, p in self.calls if m == "POST" and p == "/comments/create/")


def _handler(fake: FakeMetaculus) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _serve(self, method: str) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.removeprefix("/api")
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length)) if length else None
            status, payload = fake.answer(method, path, urllib.parse.parse_qs(parsed.query), body)
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            self._serve("GET")

        def do_POST(self) -> None:
            self._serve("POST")

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - silence the stderr access log
            return

    return Handler


@pytest.fixture
def fake_metaculus(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeMetaculus]:
    fake = FakeMetaculus()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(fake))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.base = f"http://127.0.0.1:{server.server_address[1]}/api"
    monkeypatch.setattr(poll, "API_BASE", fake.base)
    monkeypatch.setattr(poll, "REQUEST_SPACING_S", 0.0)
    monkeypatch.setattr(poll.time, "sleep", lambda _s: None)
    monkeypatch.setenv("METACULUS_TOKEN", "t")
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
