"""工具基类与注册表。"""

from __future__ import annotations

import os
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ValidationError

from ..state import ToolCallRecord


class ToolError(Exception):
    """工具执行失败的统一异常类型。"""

    def __init__(self, message: str, error_type: str = "tool_error", retryable: bool = True):
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


def _run_with_timeout(fn: Any, kwargs: dict[str, Any], timeout: float) -> Any:
    """在守护线程中执行工具，超时则抛出 timeout 类型的 ToolError。

    线程无法被强制杀死；使用 daemon 线程而不是线程池，至少保证：
    - 不会因线程池未回收而泄漏执行器；
    - 超时任务不会阻塞进程退出（解释器不会 join 守护线程）。
    对需要真正取消的长任务，应替换为进程池或可取消执行器。
    """
    if timeout <= 0:
        return fn(**kwargs)

    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn(**kwargs)
        except BaseException as exc:  # noqa: BLE001 - 原样转交给调用线程
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise ToolError(f"工具执行超时(>{timeout:g}s)", error_type="timeout", retryable=True)
    if "error" in box:
        raise box["error"]
    return box.get("value")


class Tool(ABC):
    """所有工具的统一接口：Schema 由 Pydantic 模型自动导出。"""

    name: str
    description: str
    args_schema: type[BaseModel]
    timeout_seconds: float = 30.0

    @abstractmethod
    def run(self, **kwargs: Any) -> Any:
        """执行工具，成功返回结构化结果，失败抛 ToolError。"""

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
            },
        }

    def _timeout(self) -> float:
        raw = os.getenv("AGENT_TOOL_TIMEOUT")
        if raw is None:
            return self.timeout_seconds
        try:
            return float(raw)
        except ValueError:
            return self.timeout_seconds

    def __call__(self, record: ToolCallRecord) -> ToolCallRecord:
        started = time.perf_counter()
        try:
            validated = self.args_schema.model_validate(record.arguments)
            record.result = _run_with_timeout(self.run, validated.model_dump(), self._timeout())
            record.status = "success"
        except ValidationError as exc:
            record.status = "error"
            record.error_type = "invalid_arguments"
            record.retryable = True  # 模型可以修正参数后重试
            record.result = {"error": str(exc)}
        except ToolError as exc:
            record.status = "error"
            record.error_type = exc.error_type
            record.retryable = exc.retryable
            record.result = {"error": str(exc)}
        except Exception as exc:  # 兜底：绝不让工具异常击穿图
            record.status = "error"
            record.error_type = "unexpected_error"
            record.retryable = False  # 未知异常不自动重试，避免死循环
            record.result = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            record.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        return record


class ToolRegistry:
    """工具注册表：向 LLM 暴露 Function Calling Schema，向图暴露执行入口。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def names(self) -> list[str]:
        return list(self._tools)

    def execute(self, record: ToolCallRecord) -> ToolCallRecord:
        tool = self.get(record.tool_name)
        if tool is None:
            record.status = "error"
            record.error_type = "unknown_tool"
            record.retryable = True  # 模型可以改选已注册的工具
            record.result = {"error": f"未知工具: {record.tool_name}"}
            return record
        return tool(record)
