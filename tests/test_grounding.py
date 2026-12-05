"""句子级证据校验与回答降级测试。"""

from __future__ import annotations

from agent_system.graph import AgentGraph
from agent_system.grounding import split_claims, verify_grounding
from agent_system.llm.base import LLMBase
from agent_system.state import AgentState
from agent_system.tools import CalculatorTool, ToolRegistry


def test_claim_copied_from_evidence_is_supported():
    evidence = ["[doc.md:0-20] 项目的目标是构建一个多工具协同的智能 Agent。"]
    report = verify_grounding("项目的目标是构建一个多工具协同的智能 Agent。", evidence)

    assert report.claims == 1
    assert report.coverage == 1.0
    assert not report.numeric_hallucination


def test_numeric_hallucination_is_detected():
    evidence = ['calculator: {"expression": "1+1", "result": 2}']
    report = verify_grounding("计算结果：1+1 = 3", evidence)

    assert report.numeric_hallucination is True
    assert report.coverage == 0.0


def test_list_ordinals_are_not_numeric_claims():
    evidence = ["[doc.md:0-40] 第一段说明项目目标。第二段说明共享状态。"]
    report = verify_grounding("1. 项目目标。\n2. 共享状态。", evidence)

    assert report.claims == 2
    assert report.coverage == 1.0
    assert not report.numeric_hallucination


def test_decimal_value_at_claim_start_is_not_stripped_as_list_marker():
    evidence = ['structured_query: {"rows": [{"value": 0.71}, {"value": 0.69}]}']
    report = verify_grounding("0.71,0.69", evidence)

    assert report.coverage == 1.0
    assert not report.numeric_hallucination


def test_source_line_is_not_treated_as_claim():
    claims = split_claims("共享状态用于跨节点传递数据。\n证据来源：doc.md:0-10")

    assert claims == ["共享状态用于跨节点传递数据"]


class HallucinatingLLM(LLMBase):
    """规划阶段调用计算器，回答阶段编造一个不存在的数值。"""

    def invoke(self, messages, tools=None):
        for message in messages:
            if message.get("stage") == "plan":
                return {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
                        }
                    ],
                }
        return {"content": "计算结果：1+1 = 3", "tool_calls": None}


def test_unsupported_answer_is_downgraded_to_uncertain():
    registry = ToolRegistry()
    registry.register(CalculatorTool())
    graph = AgentGraph(registry, HallucinatingLLM())

    state = graph.invoke(AgentState(query="1+1"))

    assert state.answer_status == "uncertain"
    assert state.numeric_hallucination is True
    assert "证据校验" in state.answer
    assert state.finish_reason == "回答包含证据中不存在的数值，已降级"
