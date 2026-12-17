"""OpenAI 兼容 API 后端（可插拔）。"""

from __future__ import annotations

import os
import time
from typing import Any

from ..runtime import record_llm_usage
from .base import LLMBase, LLMError
from .transport import post_json


class OpenAICompatLLM(LLMBase):
    """通过环境变量配置的 OpenAI Chat Completions 兼容客户端。

    AGENT_LLM_BASE_URL  例如 https://api.openai.com/v1
    AGENT_LLM_API_KEY   你的 API Key
    AGENT_LLM_MODEL     模型名，如 gpt-4o-mini
    """

    def __init__(self) -> None:
        self.base_url = os.getenv("AGENT_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.getenv("AGENT_LLM_API_KEY", "")
        self.model = os.getenv("AGENT_LLM_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise LLMError("AGENT_LLM_API_KEY 未设置")

    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {k: v for k, v in msg.items() if k in {"role", "content", "name", "tool_call_id"}}
                for msg in messages
            ],
            "temperature": 0.2,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        max_tokens = os.getenv("AGENT_LLM_MAX_TOKENS", "").strip()
        if max_tokens:
            try:
                payload["max_tokens"] = int(max_tokens)
            except ValueError:
                pass

        started = time.perf_counter()
        data = post_json(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM 响应缺少 choices[0].message") from exc
        if not isinstance(message, dict):
            raise LLMError("LLM 响应中的 message 不是对象")

        tool_calls = message.get("tool_calls") or None
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        record_llm_usage(
            backend="openai",
            model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            tool_calls=len(tool_calls or []),
        )
        return {
            "content": message.get("content") or "",
            "tool_calls": tool_calls,
        }
