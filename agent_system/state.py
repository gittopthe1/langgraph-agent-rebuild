"""Agent 共享状态与数据结构。"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    """一次工具调用的完整轨迹记录。"""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    tool_name: str
    arguments: dict[str, Any]
    result: Any = None
    status: Literal["success", "error"] = "success"
    error_type: str | None = None
    retryable: bool = True
    # 同样的参数再调一次是否必然还是失败（区别于 retryable：换个参数可能成功）
    deterministic: bool = False
    latency_ms: float = 0.0
    # 第几轮工具执行（reflect 重规划后进入下一轮），用于前端还原调用链路
    round: int = 0
    timestamp: float = Field(default_factory=time.time)


class RunMetrics(BaseModel):
    """一次图调用的运行时度量：时间花在哪个节点、LLM 调用了几次。"""

    node_timings: list[dict[str, Any]] = Field(default_factory=list)
    llm_usage: list[dict[str, Any]] = Field(default_factory=list)
    total_ms: float = 0.0

    @property
    def llm_calls(self) -> int:
        return len(self.llm_usage)


class AgentState(BaseModel):
    """LangGraph 节点之间传递的共享状态。

    规划、执行、观察、修正四个阶段都读写同一个状态对象，
    使任务进度可追踪、可持久化、可恢复。
    """

    # 输入
    thread_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    query: str
    extra_context: str = ""

    # 规划
    goal: str = ""
    plan: list[str] = Field(default_factory=list)
    current_step: int = 0

    # 执行与观察
    pending_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)

    # 多轮对话：最近 6 条 user/assistant 消息，仅作为上下文，不作为事实依据
    history: list[dict[str, str]] = Field(default_factory=list)

    # 控制
    route: Literal["plan", "tool", "reflect", "finalize", "clarify", "abort", "approval"] = "plan"
    next_node: Literal[
        "plan", "tool", "reflect", "finalize", "clarify", "abort", "approval", "__end__"
    ] = "plan"
    need_clarification: bool = False
    clarification_question: str = ""
    retry_counts: dict[str, int] = Field(default_factory=dict)
    tool_rounds: int = 0

    # 输出与证据校验
    answer: str = ""
    answer_status: Literal[
        "answered", "uncertain", "aborted", "clarification_needed", "approval_required"
    ] = "uncertain"
    finish_reason: str = ""
    grounding_score: float = 1.0
    unsupported_claims: list[str] = Field(default_factory=list)
    numeric_hallucination: bool = False

    # 人工确认（human-in-the-loop）：高风险工具在批准前不执行
    approval_required: bool = False
    pending_approval: list[dict[str, Any]] = Field(default_factory=list)
    approved_tools: list[str] = Field(default_factory=list)

    # 元信息
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    # 运行时度量（节点耗时、LLM 调用明细）；旧记录反序列化时自动为空
    metrics: RunMetrics = Field(default_factory=RunMetrics)

    model_config = {"arbitrary_types_allowed": True}

    def touch(self) -> None:
        self.updated_at = time.time()

    def last_tool_result(self, tool_name: str | None = None) -> Any | None:
        records = reversed(self.tool_calls)
        for record in records:
            if record.status == "success" and (tool_name is None or record.tool_name == tool_name):
                return record.result
        return None
