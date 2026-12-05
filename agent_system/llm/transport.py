"""LLM HTTP 传输层：超时、重试与错误归一化。

把网络抖动、限流和 5xx 与业务错误区分开：
- 连接错误、408/409/425/429、5xx、响应体损坏 → 指数退避重试；
- 其他 4xx（鉴权失败、模型不存在等）→ 立即失败，不浪费重试次数；
- 所有失败统一抛 LLMError，图层会转成可读的 aborted 状态。
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from .base import LLMError

_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def post_json(
    url: str,
    *,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout: float | None = None,
    retries: int | None = None,
) -> dict[str, Any]:
    """POST JSON 并返回解析后的响应；失败抛出 LLMError。"""
    timeout = timeout or _env_number("AGENT_LLM_TIMEOUT", 60.0)
    retries = int(_env_number("AGENT_LLM_RETRIES", 2)) if retries is None else retries
    backoff = _env_number("AGENT_LLM_BACKOFF", 0.5)
    last_error: Exception | None = None

    for attempt in range(max(0, retries) + 1):
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            last_error = exc
        else:
            status = response.status_code
            if status < 400:
                try:
                    data = response.json()
                except ValueError as exc:
                    last_error = exc
                else:
                    if not isinstance(data, dict):
                        raise LLMError(f"LLM 响应格式异常: 期望 JSON 对象，实际 {type(data).__name__}")
                    return data
            elif status not in _RETRYABLE_STATUS:
                detail = response.text[:200] if hasattr(response, "text") else ""
                raise LLMError(f"LLM HTTP {status}: {detail}")
            else:
                last_error = LLMError(f"LLM HTTP {status}")

        if attempt < retries:
            time.sleep(backoff * (2**attempt))

    raise LLMError(f"LLM 调用失败（已重试 {max(0, retries)} 次）: {last_error}")
