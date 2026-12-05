"""真实 LLM 适配层的响应解析测试（不访问网络）。"""

from __future__ import annotations

import json

import pytest

from agent_system.llm import ollama, openai_compat
from agent_system.llm.base import LLMError
from agent_system.llm.factory import build_llm
from agent_system.llm.mock import MockLLM
from agent_system.llm.ollama import OllamaLLM
from agent_system.llm.openai_compat import OpenAICompatLLM


def test_openai_adapter_parses_tool_calls(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_API_KEY", "test-key")
    monkeypatch.setattr(
        openai_compat,
        "post_json",
        lambda *args, **kwargs: {
            "choices": [
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
                            }
                        ],
                    }
                }
            ]
        },
    )

    result = OpenAICompatLLM().invoke([{"role": "user", "content": "1+1"}])

    assert result["tool_calls"][0]["function"]["name"] == "calculator"


def test_openai_adapter_rejects_malformed_response(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_API_KEY", "test-key")
    monkeypatch.setattr(openai_compat, "post_json", lambda *args, **kwargs: {"choices": []})

    with pytest.raises(LLMError):
        OpenAICompatLLM().invoke([{"role": "user", "content": "1+1"}])


def test_ollama_adapter_normalizes_dict_arguments(monkeypatch):
    monkeypatch.setattr(
        ollama,
        "post_json",
        lambda *args, **kwargs: {
            "message": {
                "content": "",
                "tool_calls": [
                    {"function": {"name": "calculator", "arguments": {"expression": "1+1"}}}
                ],
            }
        },
    )

    result = OllamaLLM().invoke([{"role": "user", "content": "1+1"}])

    assert result["tool_calls"][0]["function"]["arguments"] == '{"expression": "1+1"}'


def test_adapters_apply_max_tokens(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_API_KEY", "test-key")
    monkeypatch.setenv("AGENT_LLM_MAX_TOKENS", "123")

    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs["payload"])
        return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(openai_compat, "post_json", fake_post)
    OpenAICompatLLM().invoke([{"role": "user", "content": "hi"}])
    assert captured["max_tokens"] == 123

    def fake_ollama(url, **kwargs):
        captured.clear()
        captured.update(kwargs["payload"])
        return {"message": {"content": "ok"}}

    monkeypatch.setattr(ollama, "post_json", fake_ollama)
    OllamaLLM().invoke([{"role": "user", "content": "hi"}])
    assert captured["options"]["num_predict"] == 123


def test_mock_keeps_scientific_notation_and_skips_missing_expression():
    mock = MockLLM()

    calls = mock._plan("计算 1e309")
    assert calls[0]["function"]["name"] == "calculator"
    assert json.loads(calls[0]["function"]["arguments"])["expression"] == "1e309"

    # 没抽到算式时不应拿默认算式（旧的 (13-5)/5*100）凑数
    names = [call["function"]["name"] for call in mock._plan("请计算一下百分比")]
    assert "calculator" not in names


def test_factory_falls_back_to_mock_without_api_key(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_BACKEND", "openai")
    monkeypatch.delenv("AGENT_LLM_API_KEY", raising=False)

    assert isinstance(build_llm(), MockLLM)
