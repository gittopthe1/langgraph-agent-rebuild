"""流式执行、运行时度量与历史删除的测试。"""

from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

import agent_system.api as api
from agent_system.api import app
from agent_system.graph import AgentGraph
from agent_system.llm.base import LLMBase, LLMError
from agent_system.llm.mock import MockLLM
from agent_system.service import AgentService
from agent_system.state import AgentState, ToolCallRecord
from agent_system.tools import CalculatorTool, ToolRegistry

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_service(monkeypatch):
    monkeypatch.setenv("AGENT_DB_PATH", ":memory:")
    monkeypatch.setattr(api, "_service", None)
    yield
    if api._service is not None:
        api._service.store.close()
        api._service = None


def _service() -> AgentService:
    return AgentService(store_path=":memory:")


def _graph(llm: LLMBase | None = None) -> AgentGraph:
    registry = ToolRegistry()
    from agent_system.tools import CalculatorTool

    registry.register(CalculatorTool())
    return AgentGraph(registry, llm or MockLLM())


def _events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_invoke_records_node_timings_and_llm_usage():
    state, context = _graph().invoke(AgentState(query="请计算 (13-5)/5*100"), return_context=True)

    assert state.answer_status == "answered"
    assert [item["node"] for item in state.metrics.node_timings] == ["plan", "tool", "finalize"]
    assert state.metrics.node_timings == context.timings
    assert state.metrics.total_ms > 0
    assert [item["node"] for item in state.metrics.llm_usage] == ["plan", "finalize"]
    assert all(item["backend"] == "mock" for item in state.metrics.llm_usage)


def test_invoke_without_context_leaves_state_untouched_by_timings():
    """裸用 graph.graph.invoke() 时没有运行时上下文，不应产生任何度量。"""
    graph = _graph()
    state = AgentState(query="请计算 (13-5)/5*100")

    result = AgentState.model_validate(graph.graph.invoke(state))

    assert result.metrics.node_timings == []
    assert result.metrics.llm_usage == []


def test_node_hook_receives_start_and_done_events():
    events: list[dict] = []
    _graph().invoke(AgentState(query="请计算 (13-5)/5*100"), on_node=events.append)

    assert [event["phase"] for event in events] == ["start", "done"] * 3
    done = [event for event in events if event["phase"] == "done"]
    assert done[0]["plan"]
    assert done[1]["tools"] == [
        {"tool": "calculator", "status": "success", "error_type": None}
    ]
    assert done[2]["status"] == "answered"


def test_node_hook_failure_does_not_break_the_run():
    def boom(_event: dict) -> None:
        raise RuntimeError("回调故意失败")

    state = _graph().invoke(AgentState(query="请计算 (13-5)/5*100"), on_node=boom)

    assert state.answer_status == "answered"


def test_stream_yields_node_events_then_final_state():
    events = list(_graph().stream(AgentState(query="请计算 (13-5)/5*100")))

    assert [event["node"] for event in events] == [
        "plan", "plan", "tool", "tool", "finalize", "finalize", "__end__",
    ]
    final = events[-1]
    assert final["state"].answer_status == "answered"
    assert final["state"].metrics.node_timings == final["timings"]
    assert final["state"].metrics.llm_usage == final["usage"]
    assert "160" in final["state"].answer


def test_stream_turns_llm_failure_into_aborted_final_event():
    class FailingLLM(LLMBase):
        def invoke(self, messages, tools=None):
            raise LLMError("模型不可用")

    events = list(_graph(FailingLLM()).stream(AgentState(query="请计算 1+1")))

    assert events[-1]["node"] == "__end__"
    assert events[-1]["state"].answer_status == "aborted"
    assert "模型调用失败" in events[-1]["state"].answer


def test_stream_restores_run_context_after_llm_failure():
    from agent_system.runtime import get_run_context

    class FailingLLM(LLMBase):
        def invoke(self, messages, tools=None):
            raise LLMError("模型不可用")

    list(_graph(FailingLLM()).stream(AgentState(query="请计算 1+1")))

    assert get_run_context() is None


def test_ollama_adapter_records_usage_with_tokens(monkeypatch):
    from agent_system.llm import ollama
    from agent_system.llm.ollama import OllamaLLM
    from agent_system.runtime import RunContext, reset_run_context, set_run_context

    monkeypatch.setattr(
        ollama,
        "post_json",
        lambda *args, **kwargs: {
            "message": {"content": "ok"},
            "prompt_eval_count": 12,
            "eval_count": 7,
        },
    )
    context = RunContext(current_node="finalize")
    token = set_run_context(context)
    try:
        OllamaLLM().invoke([{"role": "user", "content": "hi"}])
    finally:
        reset_run_context(token)

    assert context.usage == [
        {
            "node": "finalize",
            "backend": "ollama",
            "model": OllamaLLM().model,
            "latency_ms": context.usage[0]["latency_ms"],
            "prompt_tokens": 12,
            "completion_tokens": 7,
            "tool_calls": 0,
        }
    ]


def test_openai_adapter_records_usage_with_tokens(monkeypatch):
    from agent_system.llm import openai_compat
    from agent_system.llm.openai_compat import OpenAICompatLLM
    from agent_system.runtime import RunContext, reset_run_context, set_run_context

    monkeypatch.setenv("AGENT_LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        openai_compat,
        "post_json",
        lambda *args, **kwargs: {
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        },
    )
    context = RunContext(current_node="plan")
    token = set_run_context(context)
    try:
        OpenAICompatLLM().invoke([{"role": "user", "content": "hi"}])
    finally:
        reset_run_context(token)

    assert context.usage[0]["prompt_tokens"] == 5
    assert context.usage[0]["completion_tokens"] == 3
    assert context.usage[0]["backend"] == "openai"


def test_adapter_usage_is_ignored_outside_a_run(monkeypatch):
    from agent_system.llm import ollama
    from agent_system.llm.ollama import OllamaLLM
    from agent_system.runtime import get_run_context

    monkeypatch.setattr(ollama, "post_json", lambda *args, **kwargs: {"message": {"content": "ok"}})

    assert OllamaLLM().invoke([{"role": "user", "content": "hi"}])["content"] == "ok"
    assert get_run_context() is None


def test_service_stream_persists_final_state():
    service = _service()

    events = list(service.run_stream("检索项目说明", thread_id="stream-1"))

    final = events[-1]["state"]
    assert final.answer_status == "answered"
    stored = service.store.load("stream-1")
    assert stored is not None
    assert stored.metrics.node_timings == final.metrics.node_timings


def test_service_stream_approval_resumes_without_replanning(monkeypatch):
    monkeypatch.setenv("AGENT_APPROVAL_TOOLS", "calculator")
    service = _service()

    waiting = list(service.run_stream("请计算 (13-5)/5*100", thread_id="approve-1"))
    assert waiting[-1]["state"].answer_status == "approval_required"

    resumed = list(
        service.run_stream("请计算 (13-5)/5*100", thread_id="approve-1", approve_tools=["calculator"])
    )
    assert [event["node"] for event in resumed if event["phase"] == "done"] == [
        "tool", "finalize", "__end__",
    ]
    assert resumed[-1]["state"].answer_status == "answered"


def test_service_stream_rejection_ends_without_running_tools(monkeypatch):
    monkeypatch.setenv("AGENT_APPROVAL_TOOLS", "calculator")
    service = _service()
    list(service.run_stream("请计算 (13-5)/5*100", thread_id="reject-1"))

    events = list(
        service.run_stream("请计算 (13-5)/5*100", thread_id="reject-1", approve_tools=[])
    )

    assert [event["node"] for event in events] == ["__end__"]
    assert events[0]["state"].answer_status == "aborted"
    assert service.store.load("reject-1").answer_status == "aborted"


def test_run_and_stream_produce_equivalent_state():
    service = _service()

    direct = service.run("请计算 (13-5)/5*100")
    streamed = list(service.run_stream("请计算 (13-5)/5*100"))[-1]["state"]

    assert direct.answer == streamed.answer
    assert direct.answer_status == streamed.answer_status
    assert [record.tool_name for record in direct.tool_calls] == [
        record.tool_name for record in streamed.tool_calls
    ]


def test_run_stream_endpoint_emits_progress_then_result():
    response = client.post("/run/stream", json={"query": "检索项目说明"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = _events(response)
    assert events[0]["node"] == "plan"
    assert events[-1]["node"] == "__end__"
    result = events[-1]["result"]
    assert result["status"] == "answered"
    assert result["metrics"]["llm_calls"] == 2
    assert [item["node"] for item in result["metrics"]["node_timings"]] == [
        "plan", "tool", "finalize",
    ]


def test_run_stream_endpoint_persists_history_for_follow_up():
    first = _events(client.post("/run/stream", json={"query": "检索项目说明"}))
    thread_id = first[-1]["result"]["thread_id"]

    second = _events(
        client.post("/run/stream", json={"query": "共享状态的作用是什么？", "thread_id": thread_id})
    )

    assert second[-1]["result"]["thread_id"] == thread_id
    stored = client.get(f"/executions/{thread_id}").json()
    assert len(stored["history"]) == 2
    assert stored["metrics"]["node_timings"]


def test_run_endpoint_exposes_metrics():
    body = client.post("/run", json={"query": "请计算 (13-5)/5*100"}).json()

    assert body["metrics"]["llm_calls"] == 2
    assert body["metrics"]["total_ms"] > 0


def test_delete_execution_removes_record_and_history():
    created = client.post("/run", json={"query": "检索项目说明"}).json()
    thread_id = created["thread_id"]
    client.post("/run", json={"query": "共享状态的作用是什么？", "thread_id": thread_id})

    response = client.delete(f"/executions/{thread_id}")

    assert response.status_code == 200
    assert response.json() == {"deleted": True, "thread_id": thread_id}
    assert client.get(f"/executions/{thread_id}").status_code == 404
    assert all(row["thread_id"] != thread_id for row in client.get("/history").json())


def test_delete_unknown_execution_returns_404():
    assert client.delete("/executions/does-not-exist").status_code == 404


def test_store_delete_reports_whether_row_existed(tmp_path):
    from agent_system.storage import ExecutionStore

    store = ExecutionStore(tmp_path / "agent.db")
    store.save(AgentState(thread_id="t1", query="q"))

    assert store.delete("t1") is True
    assert store.delete("t1") is False
    assert store.load("t1") is None
    store.close()


def test_old_records_without_metrics_still_load(tmp_path):
    """度量字段是后加的：旧 state_json 里没有 metrics 也能反序列化。"""
    from agent_system.storage import ExecutionStore

    store = ExecutionStore(tmp_path / "legacy.db")
    legacy = AgentState(thread_id="legacy", query="旧记录")
    legacy.touch()
    with store._lock:
        store.conn.execute(
            "INSERT INTO executions (thread_id, query, state_json, answer, status, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy",
                "旧记录",
                legacy.model_dump_json(exclude={"metrics"}),
                "",
                "uncertain",
                legacy.created_at,
                legacy.updated_at,
            ),
        )
        store.conn.commit()

    loaded = store.load("legacy")

    assert loaded is not None
    assert loaded.metrics.node_timings == []
    assert loaded.metrics.llm_usage == []
    store.close()


def test_api_key_comparison_rejects_wrong_key(monkeypatch):
    monkeypatch.setenv("AGENT_API_KEY", "s3cret")

    assert client.post("/run", json={"query": "检索项目说明"}).status_code == 401
    assert (
        client.post(
            "/run", json={"query": "检索项目说明"}, headers={"X-API-Key": "s3cret"}
        ).status_code
        == 200
    )


def test_environment_does_not_leak_api_key_into_usage(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_API_KEY", "sk-should-not-appear")
    service = _service()

    state = service.run("检索项目说明")

    assert "sk-should-not-appear" not in json.dumps(
        service.snapshot(state), ensure_ascii=False, default=str
    )
    assert os.getenv("AGENT_LLM_API_KEY") == "sk-should-not-appear"


def _schema(registry: ToolRegistry, tool_name: str, field_name: str) -> str:
    for schema in registry.tool_schemas():
        if schema["function"]["name"] == tool_name:
            return schema["function"]["parameters"]["properties"][field_name]["description"]
    raise AssertionError(f"schema not found: {tool_name}.{field_name}")


def test_tool_schema_tells_planner_which_datasets_and_documents_exist():
    """参数描述里必须有真实资源清单，否则模型会编造数据集名/文档名。"""
    from agent_system.paths import resolve_root
    from agent_system.tools import (
        CalculatorTool,
        DocumentParseTool,
        KnowledgeSearchTool,
        StructuredQueryTool,
    )

    root = resolve_root()
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool(root / "data" / "knowledge"))
    registry.register(DocumentParseTool(root / "data" / "knowledge"))
    registry.register(StructuredQueryTool(root / "data"))
    registry.register(CalculatorTool())

    dataset = _schema(registry, "structured_query", "dataset")
    file_name = _schema(registry, "document_parse", "file_name")

    assert "metrics" in dataset
    assert "config.md" in file_name
    assert "project_notes.md" in file_name


def test_plan_prompt_does_not_carry_the_resource_catalog():
    """资源清单只放在参数描述里：放进 system 提示词实测会压低 3B 模型的工具调用意愿。"""
    from agent_system.paths import resolve_root
    from agent_system.tools import DocumentParseTool, StructuredQueryTool

    root = resolve_root()
    registry = ToolRegistry()
    registry.register(DocumentParseTool(root / "data" / "knowledge"))
    registry.register(StructuredQueryTool(root / "data"))

    prompt = AgentGraph(registry, MockLLM())._plan_prompt()

    assert "metrics" not in prompt
    assert "project_notes.md" not in prompt
    assert "必须调用工具" in prompt


def test_catalog_hint_does_not_mutate_the_base_schema():
    """每次 tool_schemas() 都基于 Pydantic 原始 schema 重新生成，重复调用不会叠加。"""
    from agent_system.tools import StructuredQueryTool

    registry = ToolRegistry()
    registry.register(StructuredQueryTool("data"))

    first = _schema(registry, "structured_query", "dataset")
    second = _schema(registry, "structured_query", "dataset")

    assert first == second
    assert first.count("当前可用的数据集") == 1


def test_tools_without_resources_contribute_no_catalog():
    from agent_system.tools import CalculatorTool

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    assert registry.catalog() == {}
    # 没有资源清单的工具，参数描述保持原样
    assert "当前可用" not in _schema(registry, "calculator", "expression")


def test_catalog_lists_nested_documents_with_relative_paths(tmp_path):
    from agent_system.tools import DocumentParseTool

    (tmp_path / "sub").mkdir()
    (tmp_path / "top.md").write_text("x", encoding="utf-8")
    (tmp_path / "sub" / "deep.md").write_text("y", encoding="utf-8")

    assert DocumentParseTool(tmp_path).catalog() == ["sub/deep.md", "top.md"]


def test_catalog_is_empty_when_data_directories_are_missing(tmp_path):
    from agent_system.tools import DocumentParseTool, StructuredQueryTool

    assert DocumentParseTool(tmp_path / "nope").catalog() == []
    assert StructuredQueryTool(tmp_path / "nope").catalog() == []


def test_calculator_is_added_when_planner_forgets_it():
    """问题里有明确算式但规划没调用计算器时，图会补上——不让模型心算。"""

    class SearchOnlyLLM(LLMBase):
        def invoke(self, messages, tools=None):
            if any(msg.get("stage") == "plan" for msg in messages):
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "knowledge_search",
                                "arguments": '{"query": "增长率"}',
                            },
                        }
                    ],
                }
            return {"content": "160%", "tool_calls": None}

    from agent_system.paths import resolve_root
    from agent_system.tools import KnowledgeSearchTool

    root = resolve_root()
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool(root / "data" / "knowledge"))
    registry.register(CalculatorTool())
    graph = AgentGraph(registry, SearchOnlyLLM())

    state = graph.invoke(AgentState(query="请检索证据并计算百分比 (13-5)/5*100"))

    assert [record.tool_name for record in state.tool_calls] == [
        "knowledge_search",
        "calculator",
    ]
    calculator = state.tool_calls[-1]
    assert calculator.arguments == {"expression": "(13-5)/5*100"}
    assert calculator.result["result"] == 160.0
    assert state.plan[-1] == "调用 calculator"


def test_calculator_is_not_added_without_an_expression():
    class SearchOnlyLLM(LLMBase):
        def invoke(self, messages, tools=None):
            if any(msg.get("stage") == "plan" for msg in messages):
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "knowledge_search",
                                "arguments": '{"query": "项目说明"}',
                            },
                        }
                    ],
                }
            return {"content": "ok", "tool_calls": None}

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    graph = AgentGraph(registry, SearchOnlyLLM())

    state = graph.invoke(AgentState(query="检索项目说明"))

    assert [record.tool_name for record in state.tool_calls] == ["knowledge_search"]


def test_calculator_is_not_duplicated_when_planner_calls_it():
    state = _graph().invoke(AgentState(query="请计算 (13-5)/5*100"))

    assert [record.tool_name for record in state.tool_calls] == ["calculator"]


def test_calculator_guard_requires_a_registered_calculator():
    class SearchOnlyLLM(LLMBase):
        def invoke(self, messages, tools=None):
            if any(msg.get("stage") == "plan" for msg in messages):
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "knowledge_search",
                                "arguments": '{"query": "x"}',
                            },
                        }
                    ],
                }
            return {"content": "ok", "tool_calls": None}

    from agent_system.paths import resolve_root
    from agent_system.tools import KnowledgeSearchTool

    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool(resolve_root() / "data" / "knowledge"))
    graph = AgentGraph(registry, SearchOnlyLLM())

    calls: list[dict] = []
    graph._ensure_calculator("请计算 (13-5)/5*100", calls)

    assert calls == []


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("请检索证据并计算百分比 (13-5)/5*100", "(13-5)/5*100"),
        ("请检索证据并计算差值 0.71-0.58", "0.71-0.58"),
        ("计算 1e309", "1e309"),
        ("1+1", "1+1"),
        ("计算 12.5 * 4", "12.5 * 4"),
    ],
)
def test_extract_expression_finds_real_expressions(query, expected):
    from agent_system.expressions import extract_expression

    assert extract_expression(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "请计算一下百分比",
        "解析 project_notes.md 的段落",
        "共享状态的作用是什么？",
        "统计 metrics 数据集的 count",
        "请计算 2024 年和 2023 年的差值",
        "把 3 个苹果分给 2 个人",
        "2024",
    ],
)
def test_extract_expression_ignores_bare_numbers_and_prose(query):
    """只含一个数字的文本不是算式，不能交给计算器。"""
    from agent_system.expressions import extract_expression

    assert extract_expression(query) is None


def test_tool_error_lists_available_resources():
    from agent_system.tools import DocumentParseTool, StructuredQueryTool

    missing_file = DocumentParseTool("data/knowledge")(
        ToolCallRecord(tool_name="document_parse", arguments={"file_name": "nope.md"})
    )
    missing_dataset = StructuredQueryTool("data")(
        ToolCallRecord(tool_name="structured_query", arguments={"dataset": "nope"})
    )

    assert missing_file.result["available"] == "当前可用的文档：config.md、project_notes.md"
    assert missing_dataset.result["available"] == "当前可用的数据集：metrics"


def test_tool_without_resources_has_no_error_hint():
    record = CalculatorTool()(ToolCallRecord(tool_name="calculator", arguments={"expression": "1/0"}))

    assert record.error_type == "division_by_zero"
    assert "available" not in record.result
