"""状态机行为测试：路由、拒答、追问、续跑隔离与多轮上下文。"""

from __future__ import annotations

import uuid

from agent_system.llm.base import LLMBase
from agent_system.llm.mock import MockLLM
from agent_system.service import AgentService


class RecordingLLM(LLMBase):
    """包装 MockLLM，记录每次收到的消息，用于断言历史是否真的进入 prompt。"""

    def __init__(self) -> None:
        self.inner = MockLLM()
        self.calls: list[list[dict]] = []

    def invoke(self, messages, tools=None):
        self.calls.append(messages)
        return self.inner.invoke(messages, tools)


def _service() -> AgentService:
    # 内存库：测试之间不共享状态，也不污染 data/agent.db
    return AgentService(store_path=":memory:")


def test_agent_home_env_resolves_data_root(tmp_path, monkeypatch):
    (tmp_path / "data" / "knowledge").mkdir(parents=True)
    (tmp_path / "data" / "knowledge" / "note.md").write_text("共享状态说明", encoding="utf-8")
    monkeypatch.setenv("AGENT_HOME", str(tmp_path))

    service = AgentService()
    tool = service.graph.registry.get("knowledge_search")

    assert tool is not None
    assert tool.docs


def test_read_document_allows_nested_paths_but_not_escape(tmp_path):
    knowledge = tmp_path / "data" / "knowledge"
    (knowledge / "sub").mkdir(parents=True)
    (knowledge / "sub" / "a.md").write_text("子目录内容", encoding="utf-8")
    (tmp_path / "data" / "metrics.json").write_text("[]", encoding="utf-8")

    service = AgentService(root=tmp_path, store_path=":memory:")

    assert service.read_document("sub/a.md") == "子目录内容"
    assert service.read_document("../metrics.json") == ""
    assert service.read_document("missing.md") == ""


def test_relevant_query_is_answered_with_evidence():
    service = _service()
    state = service.run("检索项目说明")

    assert state.answer_status == "answered"
    assert state.evidence
    assert any(record.tool_name == "knowledge_search" for record in state.tool_calls)


def test_irrelevant_query_is_refused():
    service = _service()
    state = service.run("今天天气怎么样")

    assert state.answer_status == "uncertain"
    assert not state.evidence
    assert "信息不足" in state.answer or "无法" in state.answer


def test_greeting_triggers_clarification():
    service = _service()
    state = service.run("你好")

    assert state.answer_status == "clarification_needed"
    assert state.clarification_question
    assert not state.tool_calls

    chain = service.snapshot(state)["tool_chain"]
    assert [node["kind"] for node in chain] == ["plan", "clarify"]
    assert chain[0]["status"] == "skipped"


def test_short_arithmetic_is_not_clarified():
    service = _service()
    state = service.run("1+1")

    assert state.answer_status == "answered"
    assert state.tool_calls[0].tool_name == "calculator"
    assert "2" in state.answer


def test_file_typo_recovers_via_reflect():
    service = _service()
    state = service.run("解析 project_note.md 的段落")

    assert state.answer_status == "answered"
    assert [record.status for record in state.tool_calls] == ["error", "success"]
    assert [record.round for record in state.tool_calls] == [1, 2]
    assert "project_notes.md" in state.answer

    chain = service.snapshot(state)["tool_chain"]
    assert [node["kind"] for node in chain] == ["plan", "tool", "tool", "finalize"]
    assert chain[1]["round"] == 1
    assert chain[2]["round"] == 2
    assert chain[2]["retry_after_error"] is True
    assert chain[2]["tool_index"] == 1
    assert chain[1]["tool_index"] == 0


def test_missing_document_aborts_with_reason():
    service = _service()
    state = service.run("解析一个不存在的文档 missing.md 的段落")

    assert state.answer_status == "aborted"
    assert "不存在" in state.answer
    assert state.tool_calls[0].error_type == "file_not_found"

    chain = service.snapshot(state)["tool_chain"]
    assert [node["kind"] for node in chain] == ["plan", "tool", "abort"]
    assert chain[1]["status"] == "error"


def test_division_by_zero_refuses():
    service = _service()
    state = service.run("请计算 1/0")

    assert state.answer_status == "uncertain"
    assert state.tool_calls[0].error_type == "division_by_zero"


def test_extra_context_does_not_replace_query():
    service = _service()
    state = service.run("检索项目说明", extra_context="只回答有证据的部分")

    assert state.answer_status == "answered"
    assert state.evidence
    assert any(record.tool_name == "knowledge_search" for record in state.tool_calls)


def test_resume_does_not_reuse_previous_evidence():
    service = _service()
    thread_id = uuid.uuid4().hex

    first = service.run("检索项目说明", thread_id=thread_id)
    assert first.answer_status == "answered"
    assert first.evidence

    second = service.run("今天天气如何", thread_id=thread_id)
    assert second.answer_status == "uncertain"
    assert second.evidence == []
    assert all(record.tool_name == "knowledge_search" for record in second.tool_calls)


def test_zero_history_window_disables_context():
    service = _service()
    service.graph.history_window = 0
    thread_id = uuid.uuid4().hex

    service.run("检索项目说明", thread_id=thread_id)
    second = service.run("共享状态的作用是什么？", thread_id=thread_id)

    assert second.history == []


def test_high_risk_tool_waits_for_approval_then_resumes():
    service = _service()
    service.graph.approval_tools = {"calculator"}
    thread_id = uuid.uuid4().hex

    first = service.run("1+1", thread_id=thread_id)
    assert first.answer_status == "approval_required"
    assert first.approval_required
    assert first.tool_calls == []
    assert first.pending_approval[0]["name"] == "calculator"

    second = service.run("1+1", thread_id=thread_id, approve_tools=["calculator"])
    assert second.answer_status == "answered"
    assert second.approval_required is False
    assert "2" in second.answer


def test_high_risk_tool_can_be_rejected():
    service = _service()
    service.graph.approval_tools = {"calculator"}
    thread_id = uuid.uuid4().hex

    service.run("1+1", thread_id=thread_id)
    rejected = service.run("1+1", thread_id=thread_id, approve_tools=[])

    assert rejected.answer_status == "aborted"
    assert rejected.tool_calls == []
    assert "取消" in rejected.answer


def test_history_char_budget_limits_context():
    service = _service()
    service.graph.history_char_budget = 30
    thread_id = uuid.uuid4().hex

    service.run("检索项目说明", thread_id=thread_id)
    second = service.run("共享状态的作用是什么？", thread_id=thread_id)

    assert len(second.history) <= 1


def test_resume_keeps_history_and_passes_it_to_llm():
    service = _service()
    recorder = RecordingLLM()
    service.graph.llm = recorder
    thread_id = uuid.uuid4().hex

    service.run("检索项目说明", thread_id=thread_id)
    service.run("共享状态的作用是什么？", thread_id=thread_id)

    second_run_messages = [
        message
        for call in recorder.calls
        for message in call
        if message.get("role") in {"user", "assistant"}
    ]
    contents = [str(message["content"]) for message in second_run_messages]
    assert any("检索项目说明" in content for content in contents)
