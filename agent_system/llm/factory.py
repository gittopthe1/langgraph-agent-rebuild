"""LLM 后端工厂与降级策略。"""

from __future__ import annotations

import logging
import os

from .base import LLMBase
from .mock import MockLLM
from .ollama import OllamaLLM
from .openai_compat import OpenAICompatLLM

logger = logging.getLogger(__name__)


def build_llm() -> LLMBase:
    """按 AGENT_LLM_BACKEND 选择后端；真实后端不可用时自动降级到 Mock。"""

    backend = os.getenv("AGENT_LLM_BACKEND", "mock").lower()

    if backend == "openai":
        try:
            return OpenAICompatLLM()
        except Exception as exc:
            logger.warning("OpenAI 后端初始化失败，降级到 Mock: %s", exc)
            return MockLLM()
    if backend == "ollama":
        return OllamaLLM()
    return MockLLM()
