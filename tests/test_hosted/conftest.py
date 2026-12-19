"""Local, deterministic HTTP transport for the public SDK tests."""
from __future__ import annotations

from collections import deque
from typing import Any

import pytest
try:
    import httpx
except ImportError:  # The hosted test module skips itself before requesting fixtures.
    httpx = None  # type: ignore[assignment]


class StubServer:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.replies: deque[httpx.Response | Exception] = deque()

    def queue(self, status: int = 200, body: Any = None,
              headers: dict[str, str] | None = None) -> None:
        self.replies.append(httpx.Response(status, json={} if body is None else body,
                                           headers=headers))

    def fail(self, error: Exception) -> None:
        self.replies.append(error)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert self.replies, f"Unexpected request: {request.method} {request.url}"
        reply = self.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> StubServer:
    """Install MockTransport on SDK-created clients without touching the network."""
    from graph_attention_engine.hosted import _http

    stub = StubServer()
    original_client = httpx.Client

    def client(*args: Any, **kwargs: Any) -> httpx.Client:
        return original_client(*args, transport=httpx.MockTransport(stub.handle), **kwargs)

    monkeypatch.setattr(_http.httpx, "Client", client)
    monkeypatch.setattr(_http.time, "sleep", lambda _seconds: None)
    return stub
