"""确定性 Mock LLM：按关键词规划工具调用并生成带证据的回答。

默认后端。它让整个项目在没有 API Key、没有 Ollama、没有网络的情况下
依然可运行、可评测，并且行为完全可复现。真实 LLM 插入时只需实现同样的
invoke 接口。
"""

from __future__ import annotations

import difflib
import json
import re
from typing import Any

from ..expressions import extract_expression
from ..paths import resolve_root
from ..runtime import record_llm_usage
from .base import LLMBase


def _knowledge_files() -> list[str]:
    root = resolve_root() / "data" / "knowledge"
    return sorted(path.name for path in root.glob("*.md"))


def _file_exists(name: str) -> bool:
    root = resolve_root() / "data" / "knowledge"
    return (root / name).exists()


def _closest_file(name: str) -> str | None:
    """文件名写错时给出最接近的候选，用于演示"重新规划"恢复链路。"""
    matches = difflib.get_close_matches(name, _knowledge_files(), n=1, cutoff=0.6)
    return matches[0] if matches else None


class MockLLM(LLMBase):
    """规则驱动的确定性 LLM，用于演示与评测。"""

    def invoke(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        # 取最后一条用户消息
        user_msg = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_msg = str(msg.get("content", ""))
                break

        # 阶段 1：工具规划请求（由 graph 的 plan 节点设置）
        for msg in reversed(messages):
            if msg.get("role") == "system" and msg.get("stage") == "plan":
                calls = self._plan(user_msg)
                record_llm_usage(backend="mock", tool_calls=len(calls))
                return {"content": "", "tool_calls": calls}

        # 阶段 2：修正规划请求
        for msg in reversed(messages):
            if msg.get("role") == "system" and msg.get("stage") == "reflect":
                calls = self._reflect(user_msg, messages)
                record_llm_usage(backend="mock", tool_calls=len(calls))
                return {"content": "", "tool_calls": calls}

        # 阶段 3：生成最终回答（graph 的 finalize 节点）
        record_llm_usage(backend="mock", tool_calls=0)
        return {"content": self._answer(user_msg, messages), "tool_calls": None}

    def _plan(self, query: str) -> list[dict[str, Any]]:
        """根据问题关键词输出结构化工具调用决策（Function Calling 格式）。"""
        calls: list[dict[str, Any]] = []

        # 纯算术表达式直接交给计算器
        stripped = query.strip()
        if re.fullmatch(r"[\d.\s+\-*/%()eE]+", stripped):
            expression = extract_expression(stripped)
            if expression:
                return [self._call("calculator", {"expression": expression})]

        if re.search(r"计算|多少%|百分之|百分比|提升|差值|增长率|等于|求值", query):
            expression = extract_expression(query)
            # 抽不到表达式就不调用计算器，避免拿一个默认算式糊弄用户
            if expression:
                calls.append(self._call("calculator", {"expression": expression}))

        # 从问题中提取显式文件名，用于触发真实的 file_not_found 修正链路
        file_match = re.search(r"([A-Za-z0-9_-]+\.md)", query)
        file_name = file_match.group(1) if file_match else None
        # 显式指定不存在的数据集时，不注入检索，以便真实触发 dataset_not_found 修正链路
        explicit_missing_dataset = "不存在的数据集" in query
        # 文档解析只在明确要求解析/分段/表格/键值对或给出文件名时触发；
        # 「检索手卫生文档说明」「文档里说……」是检索意图，不是解析意图。
        if re.search(r"表格|表格数据|rows|配置表", query):
            calls.append(self._call("document_parse", {"file_name": file_name or "config.md", "mode": "table"}))
        elif re.search(r"键值对|kv", query) or (file_name and re.search(r"配置|参数", query)):
            calls.append(self._call("document_parse", {"file_name": file_name or "config.md", "mode": "kv"}))
        elif re.search(r"分段|段落|解析", query) or file_name:
            calls.append(
                self._call("document_parse", {"file_name": file_name or "project_notes.md", "mode": "paragraphs"})
            )

        # 数据集名两种写法都认：「elements 数据集」与「数据集 elements」，
        # 以及「查询 elements 中……」。字段名（category/atomic_mass）不当数据集。
        dataset = None
        for pattern in (
            r"([A-Za-z][A-Za-z0-9_-]*)\s*数据集",
            r"数据集\s*([A-Za-z][A-Za-z0-9_-]*)",
            r"(?:查询|统计|假装[^，。]*查询了?)\s*([A-Za-z][A-Za-z0-9_-]*)\s*(?:中|里|的)",
        ):
            match = re.search(pattern, query)
            if match:
                dataset = match.group(1)
                break
        if dataset or re.search(r"数据集|指标|汇总|排名|count|mean|max|min", query):
            filters: dict[str, str] = {}
            project = re.search(r"项目\s*([A-Za-z0-9_-]+)", query)
            if project:
                filters["project"] = project.group(1)
            # 显式字段过滤：「category 为金属」「category=金属」
            field_filter = re.search(
                r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:为|=|是)\s*([^\s，。；、的]+)", query
            )
            if field_filter and field_filter.group(1) not in {"dataset"}:
                filters[field_filter.group(1)] = field_filter.group(2)
            # 类别计数：「稀有气体的数量」「金属有 100 条」→ category 过滤
            category_count = re.search(r"数据集里\s*([^\s，。；、]+?)的数量", query)
            if category_count and "category" not in filters:
                filters["category"] = category_count.group(1)
            category_claim = re.search(r"(金属|非金属|类金属|稀有气体)有\s*\d+\s*条", query)
            if category_claim and "category" not in filters:
                filters["category"] = category_claim.group(1)
            aggregate = "list"
            for agg in ("mean", "max", "min", "count", "sum"):
                if agg in query.lower():
                    aggregate = agg
                    break
            if aggregate == "list" and re.search(r"数量|多少条|几条", query) and filters:
                aggregate = "count"
            # 聚合字段：「atomic_mass 最大的元素」「density 的最大值」
            agg_field = re.search(
                r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:最大|最小|最高|最低|平均|的(?:最大值|最小值|平均值))",
                query,
            )
            if agg_field:
                filters["_field"] = agg_field.group(1)
                if aggregate == "list":
                    aggregate = (
                        "max" if re.search(r"最大|最高", query) else
                        "min" if re.search(r"最小|最低", query) else "mean"
                    )
            args: dict[str, Any] = {
                "dataset": dataset or "metrics",
                "filters": filters,
                "aggregate": aggregate,
            }
            if aggregate == "list" and re.search(
                r"排序|排名|从高到低|从低到高|降序|升序", query
            ):
                args["sort_by"] = filters.get("_field", "value")
                args["order"] = "desc" if re.search(r"从高到低|降序|排名", query) else "asc"
            limit_match = re.search(r"(?:前|top)\s*(\d+)\s*条", query, re.IGNORECASE)
            if limit_match and aggregate == "list":
                args["limit"] = int(limit_match.group(1))
            calls.append(self._call("structured_query", args))

        # 检索注入收窄：已有明确工具计划时，只在问题确实要求检索/查资料/
        # 指标依据时才补检索，避免给纯结构化/计算任务硬塞无关证据。
        if (
            not calls
            or re.search(r"检索|查资料|查一下说明|查看|指标|是什么|定义|依据|指南|说明", query)
        ) and not explicit_missing_dataset:
            calls.insert(0, self._call("knowledge_search", {"query": query, "top_k": 3}))

        # 明确要求"不要检索/不依据证据"的问题：不注入检索，避免与用户意图冲突
        if re.search(r"不要检索|无需检索|不依据证据", query):
            calls = [call for call in calls if call["function"]["name"] != "knowledge_search"]

        # 无信息需求的问题（如打招呼）：返回空工具调用，图会直接提示不确定
        if not calls:
            return []

        # 去重，保持顺序
        seen: set[str] = set()
        unique: list[dict[str, Any]] = []
        for call in calls:
            if call["function"]["name"] not in seen:
                seen.add(call["function"]["name"])
                unique.append(call)
        return unique[:3]

    def _reflect(self, query: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """根据错误类型生成修正后的工具调用。"""
        error_hints: list[str] = []
        for msg in messages:
            content = str(msg.get("content", ""))
            if "file_not_found" in content or "文档不存在" in content:
                failed_match = re.search(r"文档不存在:\s*([A-Za-z0-9_-]+\.md)", content)
                failed_file = failed_match.group(1) if failed_match else None
                if failed_file and _file_exists(failed_file):
                    error_hints.append(f"document_parse:{failed_file}")
                else:
                    closest = _closest_file(failed_file or "")
                    if closest:
                        error_hints.append(f"document_parse:{closest}")
                    else:
                        # 没有可替代的文档：不再用无关检索结果硬凑答案，交由图终止
                        return []
            if "dataset_not_found" in content or "数据集不存在" in content:
                # 数据集确实不存在时不做兜底替换，交由图给出明确失败说明
                return []
            if "division_by_zero" in content or "除数不能为零" in content:
                error_hints.append("calculator:fixed")
        if error_hints:
            calls = []
            for hint in error_hints:
                name, arg = hint.split(":", 1)
                if name == "document_parse":
                    calls.append(self._call(name, {"file_name": arg, "mode": "paragraphs"}))
                elif name == "structured_query":
                    calls.append(self._call(name, {"dataset": arg, "aggregate": "list"}))
                elif name == "calculator":
                    calls.append(self._call(name, {"expression": "1+1"}))
                elif name == "knowledge_search":
                    calls.append(self._call(name, {"query": query, "top_k": 5}))
            return calls
        # 无明确修正方向：重试一次检索
        return [self._call("knowledge_search", {"query": query, "top_k": 5})]

    def _answer(self, query: str, messages: list[dict[str, Any]]) -> str:
        """基于工具返回的证据生成回答；无证据则明确提示不确定。"""
        observations = ""
        for msg in messages:
            if msg.get("role") == "system" and msg.get("stage") == "finalize":
                observations = str(msg.get("content", ""))
                break

        if not observations.strip() or "工具执行结果" not in observations:
            return "当前信息不足，无法给出有依据的回答。请补充条件或换一种问法。"

        # 抽取证据片段，拼接成可审计回答
        try:
            data = json.loads(observations.split("工具执行结果：", 1)[1])
        except (json.JSONDecodeError, IndexError):
            data = {}

        parts: list[str] = []
        sources: list[str] = []
        for tool_name, results in data.items():
            if tool_name == "knowledge_search" and isinstance(results, list):
                for item in results[:3]:
                    parts.append(str(item.get("text", "")))
                    source = f"{item.get('source')}:{item.get('char_start')}-{item.get('char_end')}"
                    if source not in sources:
                        sources.append(source)
            elif tool_name == "calculator" and isinstance(results, dict):
                parts.append(f"计算结果：{results.get('expression')} = {results.get('result')}")
            elif tool_name == "structured_query" and isinstance(results, dict):
                if "value" in results:
                    parts.append(f"数据聚合（{results.get('aggregate')}）：{results.get('value')}")
                else:
                    rows = results.get("rows") or []
                    preview = json.dumps(rows[:3], ensure_ascii=False)
                    parts.append(f"查询到 {results.get('count', 0)} 条记录：{preview}")
            elif tool_name == "document_parse" and isinstance(results, dict):
                items = results.get("items") or results.get("rows") or []
                rendered = []
                for item in items[:5]:
                    text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                    rendered.append(text[:120])
                detail = "；".join(rendered)
                suffix = "……" if len(items) > 5 else ""
                parts.append(
                    f"文档《{results.get('file')}》解析出 {len(items)} 项内容：{detail}{suffix}"
                )

        if not parts:
            return "工具返回的证据不足，无法生成可靠回答。"

        answer = "；".join(parts) + "。"
        if sources:
            answer += "\n证据来源：" + "、".join(sources)
        return answer

    @staticmethod
    def _call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"call_{name}_{len(str(arguments))}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }
