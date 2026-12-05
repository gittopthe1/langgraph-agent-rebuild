"""工具层测试：安全边界、错误分类、检索阈值、字符位置与超时。"""

from __future__ import annotations

import json
import time

import pytest
from pydantic import BaseModel

from agent_system.state import ToolCallRecord
from agent_system.tools import (
    CalculatorTool,
    DocumentParseTool,
    KnowledgeSearchTool,
    StructuredQueryTool,
)
from agent_system.tools.base import Tool, ToolError


def _record(name: str, arguments: dict) -> ToolCallRecord:
    return ToolCallRecord(tool_name=name, arguments=arguments)


def test_calculator_computes_and_rejects_code():
    tool = CalculatorTool()
    ok = tool(_record("calculator", {"expression": "(13-5)/5*100"}))
    assert ok.status == "success"
    assert ok.result["result"] == 160.0

    bad = tool(_record("calculator", {"expression": "__import__('os')"}))
    assert bad.status == "error"
    assert bad.error_type == "invalid_expression"

    boolean = tool(_record("calculator", {"expression": "True"}))
    assert boolean.status == "error"
    assert boolean.error_type == "invalid_expression"


def test_calculator_keeps_scientific_notation_and_rejects_non_finite():
    tool = CalculatorTool()

    scientific = tool(_record("calculator", {"expression": "1.5e2"}))
    assert scientific.status == "success"
    assert scientific.result["result"] == 150.0

    for expression in ["1e309", "1e309-1e309", "(-1)**0.5"]:
        record = tool(_record("calculator", {"expression": expression}))
        assert record.status == "error"
        assert record.error_type == "invalid_expression"
        assert record.retryable is False


def test_calculator_reports_division_by_zero():
    tool = CalculatorTool()
    record = tool(_record("calculator", {"expression": "1/0"}))
    assert record.status == "error"
    assert record.error_type == "division_by_zero"
    assert record.retryable is False


def test_calculator_limits_power_and_length():
    tool = CalculatorTool()
    huge = tool(_record("calculator", {"expression": "9**9**9"}))
    assert huge.status == "error"
    assert huge.error_type == "invalid_expression"

    too_long = tool(_record("calculator", {"expression": "1+" * 101 + "1"}))
    assert too_long.status == "error"
    assert too_long.error_type == "invalid_expression"


def test_document_parser_blocks_path_traversal(tmp_path):
    (tmp_path / "a.md").write_text("# 标题\n\n内容", encoding="utf-8")
    tool = DocumentParseTool(tmp_path)

    traversal = tool(_record("document_parse", {"file_name": "../a.md"}))
    assert traversal.status == "error"
    assert traversal.error_type == "invalid_arguments"
    assert traversal.retryable is False

    missing = tool(_record("document_parse", {"file_name": "missing.md"}))
    assert missing.status == "error"
    assert missing.error_type == "file_not_found"
    assert missing.retryable is True

    bad_mode = tool(_record("document_parse", {"file_name": "a.md", "mode": "xml"}))
    assert bad_mode.status == "error"
    assert bad_mode.error_type == "invalid_arguments"
    # 枚举值错误可由模型按 Schema 修正，允许重试
    assert bad_mode.retryable is True


def test_document_parser_allows_nested_paths_but_not_escape(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("子目录内容", encoding="utf-8")
    tool = DocumentParseTool(tmp_path)

    nested = tool(_record("document_parse", {"file_name": "sub/a.md"}))
    assert nested.status == "success"
    assert nested.result["file"] == "sub/a.md"
    assert nested.result["items"] == ["子目录内容"]

    outside = tool(_record("document_parse", {"file_name": "../outside.md"}))
    assert outside.status == "error"
    assert outside.error_type == "invalid_arguments"
    assert outside.retryable is False


def test_structured_query_filters_and_aggregates(tmp_path):
    rows = [
        {"project": "alpha", "value": 0.62},
        {"project": "alpha", "value": 0.58},
        {"project": "beta", "value": 0.71},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(rows), encoding="utf-8")
    tool = StructuredQueryTool(tmp_path)

    filtered = tool(_record("structured_query", {"dataset": "metrics", "filters": {"project": "alpha"}}))
    assert filtered.status == "success"
    assert filtered.result["count"] == 2

    mean = tool(
        _record(
            "structured_query",
            {"dataset": "metrics", "filters": {"project": "alpha", "_field": "value"}, "aggregate": "mean"},
        )
    )
    assert mean.status == "success"
    assert mean.result["value"] == pytest.approx(0.6)

    missing = tool(_record("structured_query", {"dataset": "nope"}))
    assert missing.status == "error"
    assert missing.error_type == "dataset_not_found"


def test_structured_query_accepts_numeric_filter_values(tmp_path):
    rows = [
        {"project": "alpha", "value": 0.62},
        {"project": "alpha", "value": 0.58},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(rows), encoding="utf-8")
    tool = StructuredQueryTool(tmp_path)

    record = tool(
        _record(
            "structured_query",
            {"dataset": "metrics", "filters": {"value": 0.62}, "aggregate": "count"},
        )
    )
    assert record.status == "success"
    assert record.result["count"] == 1


def test_structured_query_sorts_limits_and_validates(tmp_path):
    rows = [
        {"project": "alpha", "value": 0.62},
        {"project": "alpha", "value": 0.58},
        {"project": "beta", "value": 0.71},
    ]
    (tmp_path / "metrics.json").write_text(json.dumps(rows), encoding="utf-8")
    tool = StructuredQueryTool(tmp_path)

    ranked = tool(
        _record(
            "structured_query",
            {"dataset": "metrics", "sort_by": "value", "order": "desc", "limit": 2},
        )
    )
    assert ranked.status == "success"
    assert [row["value"] for row in ranked.result["rows"]] == [0.71, 0.62]

    bad_field = tool(_record("structured_query", {"dataset": "metrics", "sort_by": "nope"}))
    assert bad_field.status == "error"
    assert bad_field.error_type == "invalid_arguments"

    bad_limit = tool(
        _record(
            "structured_query",
            {"dataset": "metrics", "aggregate": "mean", "limit": 2},
        )
    )
    assert bad_limit.status == "error"
    assert bad_limit.error_type == "invalid_arguments"


def test_knowledge_search_threshold_and_offsets(tmp_path):
    text = "# 标题\n\n这是关于共享状态的说明。\n\n完全无关的句子。"
    (tmp_path / "doc.md").write_text(text, encoding="utf-8")
    tool = KnowledgeSearchTool(tmp_path, use_vector=False)

    hits = tool.run("共享状态是什么", top_k=3)
    assert hits
    top = hits[0]
    assert text[top["char_start"] : top["char_end"]] == top["text"]

    assert tool.run("今天天气怎么样", top_k=3) == []


def test_knowledge_search_uses_relative_source_for_subdirs(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.md").write_text("共享状态用于跨节点传递数据。", encoding="utf-8")
    tool = KnowledgeSearchTool(tmp_path, use_vector=False)

    hits = tool.run("共享状态", top_k=3)
    assert hits
    assert hits[0]["source"] == "sub/a.md"


def test_real_embedding_path_can_add_semantic_only_hits(tmp_path):
    (tmp_path / "doc.md").write_text("共享状态用于跨节点传递数据。", encoding="utf-8")
    tool = KnowledgeSearchTool(tmp_path, use_vector=False)

    class FakeEmbedder:
        is_fallback = False

        def search(self, query, docs, index, top_k):
            item = dict(docs[0])
            item["semantic_score"] = 0.92
            return [item]

    tool.embedder = FakeEmbedder()
    tool.vector_index = {"vectors": [[1.0]]}

    # 查询与原文没有字面 bigram 重合，只能靠"真实向量"召回
    hits = tool.run("量子纠缠", top_k=3)
    assert hits
    assert hits[0]["semantic_score"] == 0.92


def test_common_function_words_do_not_trigger_hits(tmp_path):
    (tmp_path / "doc.md").write_text("系统说明：状态正常。", encoding="utf-8")
    tool = KnowledgeSearchTool(tmp_path, use_vector=False)

    assert tool.run("系统怎么做饭", 3) == []
    assert tool.run("这个系统怎么样", 3) == []


def test_tool_timeout_is_classified(tmp_path):
    class SlowArgs(BaseModel):
        pass

    class SlowTool(Tool):
        name = "slow"
        description = "sleep"
        args_schema = SlowArgs
        timeout_seconds = 0.05

        def run(self) -> str:
            time.sleep(0.3)
            return "done"

    record = SlowTool()(_record("slow", {}))
    assert record.status == "error"
    assert record.error_type == "timeout"
    assert record.retryable is True


def test_unknown_tool_is_classified():
    from agent_system.tools import ToolRegistry

    registry = ToolRegistry()
    record = registry.execute(_record("nope", {}))
    assert record.status == "error"
    assert record.error_type == "unknown_tool"
    assert record.retryable is True


def test_tool_error_types_are_stable():
    tool = CalculatorTool()
    for expression, error_type in [
        ("1+", "invalid_expression"),
        ("1/0", "division_by_zero"),
    ]:
        record = tool(_record("calculator", {"expression": expression}))
        assert record.error_type == error_type


def test_empty_query_is_rejected(tmp_path):
    (tmp_path / "doc.md").write_text("有内容", encoding="utf-8")
    tool = KnowledgeSearchTool(tmp_path, use_vector=False)
    with pytest.raises(ToolError) as exc:
        tool.run("", 3)
    assert exc.value.error_type == "empty_query"
