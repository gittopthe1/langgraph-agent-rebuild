"""FastAPI 接口测试。"""

from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

import agent_system.api as api
from agent_system.api import app
from agent_system.service import AgentService

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_service(monkeypatch):
    """每个测试用独立的内存库，避免 API 测试写进 data/agent.db。"""
    monkeypatch.setenv("AGENT_DB_PATH", ":memory:")
    monkeypatch.setattr(api, "_service", None)
    yield
    if api._service is not None:
        api._service.store.close()
        api._service = None


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"]
    assert response.headers["X-Request-ID"]


def test_run_returns_unified_response():
    response = client.post("/run", json={"query": "检索项目说明"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["evidence_count"] > 0
    assert len(body["evidence"]) == body["evidence_count"]
    assert body["thread_id"]
    assert isinstance(body["tool_trace"], list)
    assert body["tool_trace"][0]["round"] == 1
    chain = body["tool_chain"]
    assert chain[0]["kind"] == "plan"
    assert any(node["kind"] == "tool" for node in chain)
    assert chain[-1]["kind"] == "finalize"
    assert body["grounding_score"] > 0
    assert body["approval_required"] is False


def test_empty_query_rejected():
    response = client.post("/run", json={"query": ""})
    assert response.status_code == 422


def test_whitespace_query_rejected():
    response = client.post("/run", json={"query": "   "})
    assert response.status_code == 422


def test_ready_and_version():
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    from agent_system import __version__

    assert client.get("/health").json()["version"] == __version__


def test_oversized_query_rejected():
    response = client.post("/run", json={"query": "x" * 5000})
    assert response.status_code == 422


def test_history_and_stats():
    assert client.get("/history?limit=5").status_code == 200
    stats = client.get("/stats").json()
    assert {"total", "answered", "by_status"} <= set(stats)


def test_frontend_page_and_assets():
    page = client.get("/")
    assert page.status_code == 200
    assert "Agent Console" in page.text

    assert client.get("/static/styles.css").status_code == 200
    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "runTask" in js.text


def test_execution_detail_endpoint():
    created = client.post("/run", json={"query": "1+1"}).json()
    response = client.get(f"/executions/{created['thread_id']}")
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "1+1"
    assert body["status"] == "answered"
    assert "history" in body
    assert body["evidence"][0]["kind"] == "tool"

    assert client.get("/executions/not-exists").status_code == 404


def test_multiturn_history_persists_in_execution():
    thread_id = f"api-multiturn-{uuid.uuid4().hex[:8]}"
    first = client.post("/run", json={"query": "检索项目说明", "thread_id": thread_id}).json()
    assert first["status"] == "answered"

    second = client.post(
        "/run", json={"query": "共享状态的作用是什么？", "thread_id": thread_id}
    ).json()
    assert second["status"] == "answered"

    detail = client.get(f"/executions/{thread_id}").json()
    assert [turn["role"] for turn in detail["history"]] == ["user", "assistant"]
    assert detail["history"][0]["content"] == "检索项目说明"
    assert detail["query"] == "共享状态的作用是什么？"


def test_evidence_page_and_documents_endpoint():
    page = client.get("/evidence")
    assert page.status_code == 200
    assert "证据查看器" in page.text

    created = client.post("/run", json={"query": "检索项目说明"}).json()
    evidence = created["evidence"]
    assert evidence
    first = evidence[0]
    assert first["source"] == "project_notes.md"
    assert first["char_start"] is not None and first["char_end"] is not None

    document = client.get(f"/documents/{first['source']}")
    assert document.status_code == 200
    text = document.json()["text"]
    assert text[first["char_start"] : first["char_end"]] == first["text"]

    assert client.get("/documents/missing.md").status_code == 404


def test_nested_document_endpoint(tmp_path, monkeypatch):
    knowledge = tmp_path / "data" / "knowledge" / "sub"
    knowledge.mkdir(parents=True)
    (knowledge / "a.md").write_text("子目录内容", encoding="utf-8")
    (tmp_path / "data" / "metrics.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(
        api, "_service", AgentService(root=tmp_path, store_path=":memory:")
    )

    response = client.get("/documents/sub/a.md")
    assert response.status_code == 200
    assert response.json()["text"] == "子目录内容"
    assert response.json()["file"] == "sub/a.md"


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "agent_executions_total" in response.text


def test_optional_api_key(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "secret")
    assert client.post("/run", json={"query": "1+1"}).status_code == 401

    ok = client.post("/run", json={"query": "1+1"}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
