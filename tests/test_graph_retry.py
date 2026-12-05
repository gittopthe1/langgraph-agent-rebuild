"""状态机重试/终止路径测试：用始终失败的假工具覆盖 abort 分支。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from agent_system.graph import AgentGraph
from agent_system.llm.base import LLMBase, LLMError
from agent_system.state import AgentState
from agent_system.tools.base import Tool, ToolError, ToolRegistry


class _EmptyArgs(BaseModel):
    pass


class BoomTool(Tool):
    name = "boom"
    description = "always fails"
    args_schema = _EmptyArgs

    def run(self) -> Any:
        raise ToolError("BOOM", error_type="tool_error", retryable=True)


class AlwaysCallLLM(LLMBase):
    """规划/修正阶段总是返回同一个工具调用，模拟无法自愈的错误。"""

    def invoke(self, messages, tools=None):
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "boom", "arguments": "{}"},
                }
            ],
        }


def _graph(max_retries: int, max_tool_rounds: int) -> AgentGraph:
    registry = ToolRegistry()
    registry.register(BoomTool())
    return AgentGraph(
        registry,
        AlwaysCallLLM(),
        max_retries=max_retries,
        max_tool_rounds=max_tool_rounds,
    )


def test_retry_limit_aborts():
    state = _graph(max_retries=1, max_tool_rounds=4).invoke(
        AgentState(query="执行一个会失败的任务")
    )

    assert state.answer_status == "aborted"
    assert "重试次数" in state.finish_reason
    assert len(state.tool_calls) == 2


def test_tool_round_limit_aborts():
    state = _graph(max_retries=10, max_tool_rounds=1).invoke(
        AgentState(query="执行一个会失败的任务")
    )

    assert state.answer_status == "aborted"
    assert "轮次" in state.finish_reason
    assert len(state.tool_calls) == 2


class FailingLLM(LLMBase):
    def invoke(self, messages, tools=None):
        raise LLMError("connection refused")


def test_llm_failure_returns_aborted_state_instead_of_crashing():
    graph = AgentGraph(ToolRegistry(), FailingLLM())
    state = graph.invoke(AgentState(query="检索项目说明"))

    assert state.answer_status == "aborted"
    assert "模型调用失败" in state.answer
    assert state.finish_reason == "LLM 调用异常"


def test_refusal_detection_only_matches_prefix():
    assert AgentGraph._looks_like_refusal("信息不足，无法给出有依据的回答。")
    assert not AgentGraph._looks_like_refusal("系统对不确定信息会提示信息不足。")
