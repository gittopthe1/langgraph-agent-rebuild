"""空规划追问、确定性失败重复拦截、回答句式约束的测试。

这三处都是针对真实模型（qwen2.5:3b）实测出来的失败模式加的护栏，
Mock 后端下它们不会触发，所以这里用最小的假 LLM 单独验证。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from agent_system.graph import AgentGraph
from agent_system.llm.base import LLMBase
from agent_system.paths import resolve_root
from agent_system.state import AgentState, ToolCallRecord
from agent_system.tools import KnowledgeSearchTool, Tool, ToolError, ToolRegistry


def _search_graph(llm: LLMBase) -> AgentGraph:
    registry = ToolRegistry()
    registry.register(KnowledgeSearchTool(resolve_root() / "data" / "knowledge"))
    return AgentGraph(registry, llm)


def _call(name: str, arguments: str) -> dict[str, Any]:
    return {"id": "call_1", "type": "function", "function": {"name": name, "arguments": arguments}}


class _EmptyPlanLLM(LLMBase):
    """第一次规划不调用任何工具，被追问后调用 knowledge_search。"""

    def __init__(self) -> None:
        self.plan_calls = 0

    def invoke(self, messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        if any(msg.get("stage") == "plan" for msg in messages):
            self.plan_calls += 1
            if self.plan_calls == 1:
                return {"content": "", "tool_calls": None}
            return {
                "content": "",
                "tool_calls": [_call("knowledge_search", '{"query": "异常处理"}')],
            }
        return {"content": "系统设置异常捕获、重试与兜底分支。", "tool_calls": None}


class _AlwaysEmptyLLM(LLMBase):
    def __init__(self) -> None:
        self.plan_calls = 0

    def invoke(self, messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        if any(msg.get("stage") == "plan" for msg in messages):
            self.plan_calls += 1
        return {"content": "", "tool_calls": None}


# ---------------------------------------------------------------- 空规划追问


def test_empty_plan_is_asked_once_more():
    """空规划在本系统里必然拒答，所以用 user 消息再问一次。"""
    llm = _EmptyPlanLLM()
    state = _search_graph(llm).invoke(AgentState(query="系统如何处理异常？"))

    assert llm.plan_calls == 2
    assert [record.tool_name for record in state.tool_calls] == ["knowledge_search"]
    assert state.answer_status == "answered"


def test_empty_plan_twice_falls_through_to_direct_answer():
    llm = _AlwaysEmptyLLM()
    state = _search_graph(llm).invoke(AgentState(query="系统如何处理异常？"))

    assert llm.plan_calls == 2  # 至多再问一次
    assert state.plan == ["直接回答"]
    assert state.tool_calls == []
    assert state.answer_status == "uncertain"


def test_replan_nudge_is_a_user_message_not_a_system_message():
    """同样的话放进 system 消息时，3B 模型一次都救不回来。"""
    llm = _EmptyPlanLLM()
    graph = _search_graph(llm)
    captured: list[list[dict[str, Any]]] = []
    inner = llm.invoke

    def spy(messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        captured.append(messages)
        return inner(messages, tools)

    llm.invoke = spy  # type: ignore[method-assign]
    graph.invoke(AgentState(query="系统如何处理异常？"))

    nudge = captured[1][-1]
    assert nudge["role"] == "user"
    assert nudge["content"] == AgentGraph._REPLAN_NUDGE
    # 追问是在原对话后追加一条，不重写原提示词
    assert captured[1][:-1] == captured[0]


def test_empty_plan_with_history_is_not_asked_again():
    """带历史的追问很可能确实不需要工具，不强行要求。"""
    llm = _EmptyPlanLLM()
    state = AgentState(query="那超时呢？")
    state.history = [
        {"role": "user", "content": "系统如何处理异常？"},
        {"role": "assistant", "content": "系统设置异常捕获、重试与兜底分支。"},
    ]

    _search_graph(llm).invoke(state)

    assert llm.plan_calls == 1


def test_greeting_is_not_asked_again():
    """纯问候已由 clarify 拦截，不应该多花一次 LLM 调用。"""
    llm = _EmptyPlanLLM()
    state = _search_graph(llm).invoke(AgentState(query="你好"))

    assert llm.plan_calls == 0
    assert state.answer_status == "clarification_needed"


# ------------------------------------------------------------ 重复失败拦截


def _failed_state(tool_name: str, arguments: dict[str, Any], error_type: str) -> AgentState:
    state = AgentState(query="x")
    state.tool_calls.append(
        ToolCallRecord(
            tool_name=tool_name,
            arguments=arguments,
            status="error",
            error_type=error_type,
            deterministic=True,
        )
    )
    return state


def test_repeat_guard_blocks_identical_deterministic_call():
    state = _failed_state("document_parse", {"file_name": "a.md", "mode": "kv"}, "file_not_found")

    assert AgentGraph._repeats_failed_call(
        state, [{"name": "document_parse", "arguments": {"mode": "kv", "file_name": "a.md"}}]
    )


def test_repeat_guard_blocks_same_missing_resource_with_other_arguments():
    """换一个无关参数（mode / sort_by）并不会让不存在的资源出现。"""
    state = _failed_state("document_parse", {"file_name": "a.md", "mode": "kv"}, "file_not_found")
    assert AgentGraph._repeats_failed_call(
        state, [{"name": "document_parse", "arguments": {"file_name": "a.md", "mode": "paragraphs"}}]
    )

    state = _failed_state("structured_query", {"dataset": "config", "sort_by": "a"}, "dataset_not_found")
    assert AgentGraph._repeats_failed_call(
        state, [{"name": "structured_query", "arguments": {"dataset": "config", "sort_by": "b"}}]
    )


def test_repeat_guard_allows_a_different_resource():
    state = _failed_state("document_parse", {"file_name": "a.md"}, "file_not_found")

    assert not AgentGraph._repeats_failed_call(
        state, [{"name": "document_parse", "arguments": {"file_name": "b.md"}}]
    )


def test_repeat_guard_allows_a_different_tool():
    state = _failed_state("document_parse", {"file_name": "a.md"}, "file_not_found")

    assert not AgentGraph._repeats_failed_call(
        state, [{"name": "knowledge_search", "arguments": {"query": "a.md"}}]
    )


def test_repeat_guard_ignores_other_error_types_of_the_same_resource():
    """只有"资源不存在"才按资源名归并；排序字段写错是可以改的。"""
    state = _failed_state("structured_query", {"dataset": "metrics", "sort_by": "x"}, "invalid_arguments")

    assert not AgentGraph._repeats_failed_call(
        state, [{"name": "structured_query", "arguments": {"dataset": "metrics", "sort_by": "value"}}]
    )


def test_repeat_guard_allows_retrying_transient_failures():
    """超时不是确定性的，原样重试仍然合理。"""
    state = AgentState(query="x")
    state.tool_calls.append(
        ToolCallRecord(tool_name="slow", arguments={}, status="error", error_type="timeout")
    )

    assert not AgentGraph._repeats_failed_call(state, [{"name": "slow", "arguments": {}}])


def test_repeat_guard_allows_a_mix_of_new_and_repeated_calls():
    """一批调用里只要有一个是新尝试，就不拦截。"""
    state = _failed_state("document_parse", {"file_name": "a.md"}, "file_not_found")

    assert not AgentGraph._repeats_failed_call(
        state,
        [
            {"name": "document_parse", "arguments": {"file_name": "a.md"}},
            {"name": "knowledge_search", "arguments": {"query": "a"}},
        ],
    )


def test_repeat_guard_returns_false_for_no_calls():
    state = _failed_state("document_parse", {"file_name": "a.md"}, "file_not_found")

    assert not AgentGraph._repeats_failed_call(state, [])


class _EmptyArgs(BaseModel):
    pass


class _DeterministicBoom(Tool):
    name = "boom"
    description = "总是以同一种方式失败"
    args_schema = _EmptyArgs
    failures_are_deterministic = True

    def run(self, **kwargs: Any) -> Any:
        raise ToolError("boom", error_type="tool_error", retryable=True)


class _FlakyBoom(Tool):
    name = "boom"
    description = "总是失败，但失败不是确定性的"
    args_schema = _EmptyArgs

    def run(self, **kwargs: Any) -> Any:
        raise ToolError("boom", error_type="tool_error", retryable=True)


class _StubbornLLM(LLMBase):
    """规划与修正阶段每次都输出同一个注定失败的调用。"""

    def invoke(self, messages: list[dict[str, Any]], tools: Any = None) -> dict[str, Any]:
        return {"content": "", "tool_calls": [_call("boom", "{}")]}


def test_reflect_aborts_when_correction_repeats_a_failed_call():
    registry = ToolRegistry()
    registry.register(_DeterministicBoom())
    state = AgentGraph(registry, _StubbornLLM(), max_retries=5, max_tool_rounds=8).invoke(
        AgentState(query="执行一个会失败的任务")
    )

    assert state.answer_status == "aborted"
    assert state.finish_reason == "修正后的调用与已失败的调用完全相同"
    assert len(state.tool_calls) == 1


def test_transient_failure_is_still_retried_up_to_the_limit():
    registry = ToolRegistry()
    registry.register(_FlakyBoom())
    state = AgentGraph(registry, _StubbornLLM(), max_retries=1, max_tool_rounds=4).invoke(
        AgentState(query="执行一个会失败的任务")
    )

    assert state.answer_status == "aborted"
    assert state.finish_reason == "工具重试次数超过上限"
    assert len(state.tool_calls) == 2


def test_tool_marks_deterministic_on_known_failures_only():
    registry = ToolRegistry()
    registry.register(_DeterministicBoom())

    known = registry.execute(ToolCallRecord(tool_name="boom", arguments={}))
    assert known.error_type == "tool_error"
    assert known.deterministic is True

    # 未知异常不属于"必然再次失败"，不应被重复拦截误伤
    class Exploding(Tool):
        name = "explode"
        description = "抛未知异常"
        args_schema = _EmptyArgs
        failures_are_deterministic = True

        def run(self, **kwargs: Any) -> Any:
            raise RuntimeError("unexpected")

    registry.register(Exploding())
    unexpected = registry.execute(ToolCallRecord(tool_name="explode", arguments={}))
    assert unexpected.error_type == "unexpected_error"
    assert unexpected.deterministic is False


# -------------------------------------------------------------- 回答句式约束


def test_list_answer_rule_only_applies_to_record_lists():
    rows = {"count": 2, "rows": [{"project": "alpha", "metric": "f1", "value": 0.62}]}
    rule = "查询到 N 条记录"

    assert rule in AgentGraph._answer_instruction({"structured_query": rows}, False)
    assert rule not in AgentGraph._answer_instruction({"structured_query": {"count": 6}}, False)
    assert rule not in AgentGraph._answer_instruction(
        {"calculator": {"expression": "1+1", "result": 2.0}}, False
    )
    assert rule not in AgentGraph._answer_instruction(
        {"structured_query": {"count": 0, "rows": []}}, False
    )


def test_answer_instruction_asks_for_sources_only_with_text_evidence():
    with_text = AgentGraph._answer_instruction({"document_parse": {"items": ["a"]}}, True)
    without_text = AgentGraph._answer_instruction({"calculator": {"result": 2.0}}, False)

    assert "字符位置" in with_text
    assert "字符位置" not in without_text


def test_tool_results_take_latest_success_per_tool():
    state = AgentState(query="x")
    state.tool_calls.append(
        ToolCallRecord(tool_name="calculator", arguments={}, result={"result": 1.0}, status="success")
    )
    state.tool_calls.append(
        ToolCallRecord(tool_name="calculator", arguments={}, result={"error": "x"}, status="error")
    )
    state.tool_calls.append(
        ToolCallRecord(tool_name="calculator", arguments={}, result={"result": 2.0}, status="success")
    )

    results, has_text = AgentGraph._tool_results(state)

    assert results == {"calculator": {"result": 2.0}}
    assert has_text is False
