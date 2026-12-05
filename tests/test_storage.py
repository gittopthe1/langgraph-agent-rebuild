"""SQLite 持久化测试。"""

from __future__ import annotations

import time

from agent_system.state import AgentState
from agent_system.storage import ExecutionStore


def test_store_roundtrip_and_stats(tmp_path):
    store = ExecutionStore(tmp_path / "agent.db")
    state = AgentState(query="检索项目说明")
    state.answer = "基于证据的回答"
    state.answer_status = "answered"
    state.history = [{"role": "user", "content": "上一轮问题"}]

    store.save(state)

    loaded = store.load(state.thread_id)
    assert loaded is not None
    assert loaded.query == "检索项目说明"
    assert loaded.answer == "基于证据的回答"
    assert loaded.history == [{"role": "user", "content": "上一轮问题"}]
    assert store.stats()["total"] == 1
    assert store.stats()["answered"] == 1
    assert store.stats()["by_status"] == {"answered": 1}

    rows = store.list(limit=5)
    assert rows[0]["thread_id"] == state.thread_id
    store.close()


def test_store_upserts_same_thread(tmp_path):
    store = ExecutionStore(tmp_path / "agent.db")
    state = AgentState(thread_id="t1", query="第一问")
    store.save(state)

    state.query = "第二问"
    state.answer_status = "uncertain"
    store.save(state)

    assert store.stats()["total"] == 1
    assert store.load("t1").query == "第二问"
    store.close()


def test_prune_removes_expired_records(tmp_path):
    store = ExecutionStore(tmp_path / "agent.db")
    state = AgentState(thread_id="old", query="旧任务")
    state.updated_at = time.time() - 10 * 86400
    store.save(state)

    assert store.prune(retention_days=5) == 1
    assert store.stats()["total"] == 0
    store.close()
