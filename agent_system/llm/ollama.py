"""Ollama 本地模型后端（可插拔）。"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from ..runtime import record_llm_usage
from .base import LLMBase, LLMError
from .transport import post_json


class OllamaLLM(LLMBase):
    """调用本地 Ollama /api/chat，支持 Function Calling 的模型（如 qwen2.5）。"""

    def __init__(self) -> None:
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.model = os.getenv("AGENT_LLM_MODEL", "qwen2.5:7b")

    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            # 只保留 Ollama 认识的字段，去掉内部使用的 stage 标记
            "messages": [
                {k: v for k, v in msg.items() if k in {"role", "content", "images", "tool_calls"}}
                for msg in messages
            ],
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        options: dict[str, Any] = {}
        # Agent 场景需要稳定的工具选择与措辞，默认低温度
        temperature = os.getenv("AGENT_LLM_TEMPERATURE", "0.2").strip()
        if temperature:
            try:
                options["temperature"] = float(temperature)
            except ValueError:
                pass
        max_tokens = os.getenv("AGENT_LLM_MAX_TOKENS", "").strip()
        if max_tokens:
            try:
                options["num_predict"] = int(max_tokens)
            except ValueError:
                pass
        if options:
            payload["options"] = options

        started = time.perf_counter()
        # CPU 推理单次调用可达分钟级：超时可由 AGENT_LLM_TIMEOUT 调整，
        # 默认 120 秒与此前写死值一致。
        try:
            timeout = float(os.getenv("AGENT_LLM_TIMEOUT", "120"))
        except ValueError:
            timeout = 120.0
        data = post_json(f"{self.base_url}/api/chat", payload=payload, timeout=timeout)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        message = data.get("message")
        if not isinstance(message, dict):
            raise LLMError("Ollama 响应缺少 message 对象")

        tool_calls = None
        if message.get("tool_calls"):
            try:
                tool_calls = [
                    {
                        "id": f"call_{index}",
                        "type": "function",
                        "function": {
                            "name": call["function"]["name"],
                            # Ollama 可能直接返回 dict，统一转成 JSON 字符串
                            "arguments": call["function"].get("arguments", {})
                            if isinstance(call["function"].get("arguments", {}), str)
                            else json.dumps(
                                call["function"].get("arguments", {}), ensure_ascii=False
                            ),
                        },
                    }
                    for index, call in enumerate(message["tool_calls"])
                ]
            except (KeyError, TypeError, AttributeError) as exc:
                raise LLMError("Ollama tool_calls 格式异常") from exc
        record_llm_usage(
            backend="ollama",
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            tool_calls=len(tool_calls or []),
        )
        return {"content": message.get("content") or "", "tool_calls": tool_calls}
