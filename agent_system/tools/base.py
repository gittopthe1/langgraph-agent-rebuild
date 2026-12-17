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
    # 工具自身的失败是否确定：同样的参数再调一次必然得到同样的错误。
    # 与 retryable 是两回事——"文档不存在"可以换个文件名重试（retryable=True），
    # 但原样重试一定还是失败（deterministic=True）。超时和未知异常不算。
    failures_are_deterministic: bool = False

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

    def catalog(self) -> list[str]:
        """工具实际可访问的资源清单（数据集名、文档名等）。

        规划器只能调用真实存在的资源；不提供清单的工具返回空列表。
        """
        return []

    def catalog_fields(self) -> dict[str, str]:
        """资源清单对应的参数名，例如 {"dataset": "数据集"}。"""
        return {}

    def _error_hint(self) -> dict[str, str]:
        """工具失败时附带的"可用资源"提示。

        重新规划时模型只看得到错误信息；只说"数据集不存在: config"它无从知道
        该改成什么，附上清单后它才可能纠正参数。T23（文件名写错）的恢复靠的
        就是这类信息——Mock 后端自己会找最接近的文件名，真实模型不会。
        """
        resources = self.catalog()
        if not resources:
            return {}
        fields = self.catalog_fields()
        label = next(iter(fields.values()), "资源")
        return {"available": f"当前可用的{label}：{'、'.join(resources)}"}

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
            record.deterministic = self.failures_are_deterministic
            record.result = {"error": str(exc)}
        except ToolError as exc:
            record.status = "error"
            record.error_type = exc.error_type
            record.retryable = exc.retryable
            record.deterministic = self.failures_are_deterministic
            record.result = {"error": str(exc), **self._error_hint()}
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
        """Function Calling Schema；资源清单直接写进对应参数的 description。

        实测（qwen2.5:3b，各 16 次规划）：清单写进参数描述时，模型选对数据集的比例
        从 8/12 升到 12/12，调用工具的意愿不受影响（13/16）；同样的文字写进
        system 提示词时，调用工具的意愿反而掉到 7/16。参数描述离参数更近，
        小模型更容易把它当成"这个参数能填什么"，而不是一条可以忽略的说明。
        """
        schemas = []
        for tool in self._tools.values():
            schema = tool.schema()
            resources = tool.catalog()
            fields = tool.catalog_fields()
            if resources and fields:
                properties = schema["function"]["parameters"].get("properties", {})
                for field_name, label in fields.items():
                    if field_name in properties:
                        properties[field_name]["description"] = (
                            f"{properties[field_name].get('description', '')}"
                            f"。当前可用的{label}：{'、'.join(resources)}"
                        )
            schemas.append(schema)
        return schemas

    def names(self) -> list[str]:
        return list(self._tools)

    def catalog(self) -> dict[str, list[str]]:
        """各工具可访问的资源清单。"""
        return {
            name: tool.catalog()
            for name, tool in self._tools.items()
            if tool.catalog()
        }

    def execute(self, record: ToolCallRecord) -> ToolCallRecord:
        tool = self.get(record.tool_name)
        if tool is None:
            record.status = "error"
            record.error_type = "unknown_tool"
            record.retryable = True  # 模型可以改选已注册的工具
            record.result = {"error": f"未知工具: {record.tool_name}"}
            return record
        return tool(record)
