"""LLM 可插拔接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMError(Exception):
    pass


class LLMBase(ABC):
    """统一接口：输入消息与工具 Schema，输出文本或结构化工具调用。"""

    @abstractmethod
    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """返回 {"content": str, "tool_calls": list[dict] | None}。"""
