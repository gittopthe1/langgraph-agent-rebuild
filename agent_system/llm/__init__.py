"""LLM 可插拔后端。"""

from .base import LLMBase, LLMError
from .factory import build_llm
from .mock import MockLLM
from .ollama import OllamaLLM
from .openai_compat import OpenAICompatLLM

__all__ = ["LLMBase", "LLMError", "build_llm", "MockLLM", "OpenAICompatLLM", "OllamaLLM"]
