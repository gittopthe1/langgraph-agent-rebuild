"""运行时上下文：节点进度事件、节点耗时与 LLM 用量收集。

用 ContextVar 而不是把回调/用量挂在 AgentGraph 实例上，原因有两个：
- 同一个图对象会被多个请求线程并发复用，实例属性会互相串台；
- LLM 适配层需要记录用量，但它不能反过来 import graph（会循环依赖）。

上下文只在一次 invoke/resume/stream 期间存在，结束后自动还原。
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any

# 节点事件回调：参数是 {"node", "phase", "latency_ms", ...}
NodeHook = Callable[[dict[str, Any]], None]


@dataclass
class RunContext:
    """一次图调用的运行时上下文。

    usage：整次调用中每次 LLM 调用的明细（节点名、耗时、token 数）；
    timings：每个节点的耗时，用于回答"时间花在哪一步"。
    """

    on_node: NodeHook | None = None
    usage: list[dict[str, Any]] = field(default_factory=list)
    timings: list[dict[str, Any]] = field(default_factory=list)
    current_node: str = ""


_RUN_CONTEXT: ContextVar[RunContext | None] = ContextVar("agent_run_context", default=None)


def get_run_context() -> RunContext | None:
    """当前线程正在执行的图调用上下文；不在图调用内时返回 None。"""
    return _RUN_CONTEXT.get()


def set_run_context(context: RunContext) -> Token[RunContext | None]:
    return _RUN_CONTEXT.set(context)


def reset_run_context(token: Token[RunContext | None]) -> None:
    _RUN_CONTEXT.reset(token)


def record_llm_usage(**fields: Any) -> None:
    """记录一次 LLM 调用；不在图调用内（例如单测直接调用适配层）时静默忽略。

    值为 None 的字段直接丢弃，调用方不必为缺失的 token 统计做特判。
    """
    context = _RUN_CONTEXT.get()
    if context is None:
        return
    entry = {key: value for key, value in fields.items() if value is not None}
    context.usage.append({"node": context.current_node, **entry})
