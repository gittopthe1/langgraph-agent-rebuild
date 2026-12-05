"""评测集契约测试：每个任务都必须满足状态、答案与工具三方面预期。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_system.service import AgentService

ROOT = Path(__file__).resolve().parent.parent
TASKS = json.loads((ROOT / "benchmark" / "tasks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def service() -> AgentService:
    return AgentService(store_path=":memory:")


@pytest.mark.parametrize("task", TASKS, ids=[task["id"] for task in TASKS])
def test_task_meets_contract(task, service):
    state = service.run(task["query"])

    assert state.answer_status == task["expect_status"]
    assert any(re.search(pattern, state.answer) for pattern in task["expect_answer"])
    if state.answer_status == "answered":
        assert state.evidence
    assert set(record.tool_name for record in state.tool_calls) == set(task["expect_tools"])
