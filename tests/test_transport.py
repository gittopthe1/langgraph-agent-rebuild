"""LLM HTTP 传输层：重试、非重试错误与响应校验。"""

from __future__ import annotations

import httpx
import pytest

from agent_system.llm import transport
from agent_system.llm.base import LLMError


class FakeResponse:
    def __init__(self, status_code: int, payload: object = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_retries_transient_error_then_succeeds(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom")
        return FakeResponse(200, {"ok": True})

    monkeypatch.setattr(transport.httpx, "post", fake_post)
    monkeypatch.setenv("AGENT_LLM_BACKOFF", "0")

    assert transport.post_json("http://example", payload={}) == {"ok": True}
    assert len(calls) == 2


def test_server_error_is_retried(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return FakeResponse(503, text="overloaded")

    monkeypatch.setattr(transport.httpx, "post", fake_post)
    monkeypatch.setenv("AGENT_LLM_BACKOFF", "0")

    with pytest.raises(LLMError):
        transport.post_json("http://example", payload={}, retries=1)
    assert len(calls) == 2


def test_auth_error_is_not_retried(monkeypatch):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(1)
        return FakeResponse(401, text="unauthorized")

    monkeypatch.setattr(transport.httpx, "post", fake_post)

    with pytest.raises(LLMError) as exc:
        transport.post_json("http://example", payload={}, retries=3)
    assert "401" in str(exc.value)
    assert len(calls) == 1


def test_non_object_response_is_rejected(monkeypatch):
    monkeypatch.setattr(
        transport.httpx, "post", lambda *args, **kwargs: FakeResponse(200, ["not", "a", "dict"])
    )

    with pytest.raises(LLMError):
        transport.post_json("http://example", payload={}, retries=0)


def test_loopback_bypasses_env_proxy(monkeypatch):
    seen = {}

    class FakeClient:
        def __init__(self, trust_env=True):
            seen["trust_env"] = trust_env

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            seen["url"] = url
            return FakeResponse(200, {"ok": True})

    monkeypatch.setattr(transport.httpx, "Client", FakeClient)
    assert transport.post_json(
        "http://127.0.0.1:11434/api/chat", payload={}, retries=0
    ) == {"ok": True}
    assert seen["trust_env"] is False
