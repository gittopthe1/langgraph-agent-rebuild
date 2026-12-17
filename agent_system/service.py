"""Agent 服务层：组装工具、图、存储，提供统一调用入口。"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .graph import AgentGraph
from .llm import build_llm
from .paths import resolve_root
from .state import AgentState, RunMetrics
from .storage import ExecutionStore
from .tools import (
    CalculatorTool,
    DocumentParseTool,
    KnowledgeSearchTool,
    StructuredQueryTool,
    ToolRegistry,
)


class AgentService:
    """单例式服务：供 FastAPI 与评测脚本共用。"""

    def __init__(
        self,
        root: str | Path | None = None,
        store_path: str | Path | None = None,
    ) -> None:
        root = resolve_root(root)
        knowledge_dir = root / "data" / "knowledge"
        data_dir = root / "data"
        self.knowledge_dir = knowledge_dir

        registry = ToolRegistry()
        registry.register(KnowledgeSearchTool(knowledge_dir))
        registry.register(DocumentParseTool(knowledge_dir))
        registry.register(StructuredQueryTool(data_dir))
        registry.register(CalculatorTool())

        self.graph = AgentGraph(registry=registry, llm=build_llm())
        # 显式参数 > AGENT_DB_PATH > data/agent.db；测试与评测可用临时库隔离
        db_path = store_path or os.getenv("AGENT_DB_PATH") or (root / "data" / "agent.db")
        self.store = ExecutionStore(db_path)

    def run(
        self,
        query: str,
        thread_id: str | None = None,
        extra_context: str = "",
        history: list[dict[str, str]] | None = None,
        approve_tools: list[str] | None = None,
    ) -> AgentState:
        state, mode = self._prepare(query, thread_id, extra_context, history, approve_tools)
        if mode == "return":
            return state
        result = self.graph.invoke(state) if mode == "invoke" else self.graph.resume(state)
        result.touch()
        self.store.save(result)
        return result

    def run_stream(
        self,
        query: str,
        thread_id: str | None = None,
        extra_context: str = "",
        history: list[dict[str, str]] | None = None,
        approve_tools: list[str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """流式执行：逐节点产出进度事件，最后一个 ``__end__`` 事件带最终状态。

        与 run() 走完全相同的状态准备与落库逻辑，区别只是节点完成时就先返回，
        让前端在真实模型几十秒的等待里能看到进度。
        """
        state, mode = self._prepare(query, thread_id, extra_context, history, approve_tools)
        if mode == "return":
            yield {
                "node": "__end__",
                "phase": "done",
                "latency_ms": None,
                "state": state,
                "usage": [],
                "timings": [],
            }
            return
        for event in self.graph.stream(state, resume=(mode == "resume")):
            if event.get("node") == "__end__":
                result = event["state"]
                result.touch()
                self.store.save(result)
            yield event

    def _prepare(
        self,
        query: str,
        thread_id: str | None,
        extra_context: str,
        history: list[dict[str, str]] | None,
        approve_tools: list[str] | None,
    ) -> tuple[AgentState, str]:
        """准备好待执行的状态，并决定走哪条路径。

        返回 (state, mode)：invoke 新任务 / resume 审批后继续 / return 无需执行。
        """
        window = max(0, self.graph.history_window)
        if thread_id:
            state = self.store.load(thread_id)
            if state is not None and state.answer_status == "approval_required":
                # 有待确认的高风险调用：审批请求走恢复路径，不重新规划
                if approve_tools is not None:
                    return self._apply_approval(state, approve_tools)
                if query == state.query:
                    return state, "return"
            if state is None:
                state = AgentState(thread_id=thread_id, query=query)
                state.history = self._tail(history or [], window)
            else:
                # 同一 thread 的新问题是一次新任务：保留上一轮问答作为上下文，
                # 但必须清空上一轮的工具轨迹与证据，避免旧证据污染新回答。
                # HTTP 层默认传空列表；空列表不等于“清空历史”，继续沿用库里的上一轮问答
                if history:
                    state.history = self._tail(history, window)
                else:
                    state.history = self._next_history(state, window)
                state.query = query
                state.extra_context = extra_context
                self._reset_task_state(state)
        else:
            state = AgentState(query=query, extra_context=extra_context)
            state.history = self._tail(history or [], window)
        return state, "invoke"

    def _apply_approval(self, state: AgentState, approve_tools: list[str]) -> tuple[AgentState, str]:
        """处理人工确认：批准则从 tool 节点继续，拒绝则终止当前任务。"""
        required = {call["name"] for call in state.pending_approval}
        approved = required & set(approve_tools)
        if not approved:
            state.answer = "已取消需要人工确认的工具调用，未执行任何高风险操作。"
            state.answer_status = "aborted"
            state.finish_reason = "人工拒绝执行高风险工具"
            state.pending_calls = []
            state.pending_approval = []
            state.approval_required = False
            state.touch()
            self.store.save(state)
            return state, "return"

        state.approved_tools = sorted(set(state.approved_tools) | approved)
        state.answer = ""
        state.answer_status = "uncertain"
        state.finish_reason = ""
        state.approval_required = False
        state.pending_approval = []
        state.route = "tool"
        state.next_node = "tool"
        state.touch()
        return state, "resume"

    def delete(self, thread_id: str) -> bool:
        """删除一条执行记录（含其多轮历史）；不存在时返回 False。"""
        return self.store.delete(thread_id)

    def _tail(self, items: list[dict[str, str]], window: int) -> list[dict[str, str]]:
        """保留最近 window 条消息，并受字符预算约束（从最新往前累计）。"""
        if window <= 0:
            return []
        budget = max(0, self.graph.history_char_budget)
        selected: list[dict[str, str]] = []
        used = 0
        for item in reversed(items[-window:]):
            content = str(item.get("content", ""))
            if selected and used + len(content) > budget:
                break
            selected.append(item)
            used += len(content)
        return list(reversed(selected))

    def _next_history(self, state: AgentState, window: int) -> list[dict[str, str]]:
        """把上一轮的问答追加到历史，最多保留最近 window 条消息。"""
        history = list(state.history)
        if state.query and state.answer:
            history.append({"role": "user", "content": state.query})
            history.append({"role": "assistant", "content": state.answer})
        return self._tail(history, window)

    @staticmethod
    def _reset_task_state(state: AgentState) -> None:
        """清空一次任务内产生的执行状态，保留 thread_id 与 history。"""
        state.goal = ""
        state.plan = []
        state.current_step = 0
        state.pending_calls = []
        state.tool_calls = []
        state.observations = []
        state.evidence = []
        state.retry_counts = {}
        state.tool_rounds = 0
        state.route = "plan"
        state.next_node = "plan"
        state.need_clarification = False
        state.clarification_question = ""
        state.answer = ""
        state.answer_status = "uncertain"
        state.finish_reason = ""
        state.grounding_score = 1.0
        state.unsupported_claims = []
        state.numeric_hallucination = False
        state.approval_required = False
        state.pending_approval = []
        state.approved_tools = []
        state.metrics = RunMetrics()
        state.touch()

    @staticmethod
    def _result_preview(result: Any, limit: int = 2000) -> str:
        """工具结果的可读预览，供 API/前端展示；过长时截断。"""
        try:
            text = json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(result)
        return text if len(text) <= limit else text[:limit] + "……（已截断）"

    def read_document(self, file_name: str) -> str:
        """只允许读取知识库目录内的文档。"""
        if not file_name:
            return ""
        try:
            root = self.knowledge_dir.resolve()
            path = (root / file_name).resolve()
            # 允许子目录，但必须仍在知识库根目录内
            if path != root and root not in path.parents:
                return ""
            if not path.is_file():
                return ""
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def _evidence_items(self, state: AgentState) -> list[dict[str, Any]]:
        """把工具调用结果转成前端可点击的证据条目。

        知识检索自带精确字符区间；文档段落会回到原文中定位偏移；
        计算/结构化结果没有原文位置，作为工具证据展示。
        """
        items: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()

        for record in state.tool_calls:
            if record.status != "success":
                continue
            result = record.result
            if record.tool_name == "knowledge_search" and isinstance(result, list):
                for hit in result:
                    if not isinstance(hit, dict):
                        continue
                    key = ("knowledge", hit.get("source"), hit.get("char_start"), hit.get("char_end"))
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append(
                        {
                            "kind": "knowledge",
                            "tool": record.tool_name,
                            "source": hit.get("source", ""),
                            "text": hit.get("text", ""),
                            "char_start": hit.get("char_start"),
                            "char_end": hit.get("char_end"),
                            "score": hit.get("score"),
                        }
                    )
            elif record.tool_name == "document_parse" and isinstance(result, dict):
                source = result.get("file", "")
                content = self.read_document(source) if source else ""
                cursor = 0
                for entry in result.get("items") or result.get("rows") or []:
                    if isinstance(entry, str):
                        text = entry
                        start = end = None
                        if content:
                            index = content.find(text, cursor)
                            if index < 0:
                                index = content.find(text)
                            if index >= 0:
                                start, end = index, index + len(text)
                                cursor = end
                    else:
                        text = json.dumps(entry, ensure_ascii=False)
                        start = end = None
                    key = ("document", source, start, text)
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append(
                        {
                            "kind": "document",
                            "tool": record.tool_name,
                            "source": source,
                            "text": text,
                            "char_start": start,
                            "char_end": end,
                            "mode": result.get("mode"),
                        }
                    )
            elif record.tool_name in {"structured_query", "calculator"}:
                text = json.dumps(result, ensure_ascii=False)
                key = ("tool", record.tool_name, text[:80])
                if key in seen:
                    continue
                seen.add(key)
                items.append(
                    {
                        "kind": "tool",
                        "tool": record.tool_name,
                        "source": record.tool_name,
                        "text": text,
                        "char_start": None,
                        "char_end": None,
                    }
                )
        return items[:100]

    @staticmethod
    def _terminal_chain_node(state: AgentState) -> dict[str, Any]:
        status = state.answer_status
        if status == "approval_required":
            kind, label = "approval", "等待人工确认"
        elif status == "clarification_needed":
            kind, label = "clarify", "追问补充"
        elif status == "aborted":
            kind, label = "abort", "任务终止"
        else:
            kind, label = "finalize", "汇总回答"
        if kind == "clarify":
            detail = state.clarification_question or state.finish_reason
        else:
            detail = state.finish_reason or state.answer[:120]
        return {
            "kind": kind,
            "label": label,
            "detail": detail,
            "status": status,
            "round": state.tool_rounds,
            "tool_index": None,
            "error_type": None,
            "latency_ms": None,
            "retry_after_error": False,
        }

    def _tool_chain(self, state: AgentState) -> list[dict[str, Any]]:
        """把 plan → tool → finalize 还原成可展示的调用链路。

        每个工具节点带 tool_index，前端点击链路节点即可定位到对应调用明细；
        round 来自 ToolCallRecord，reflect 重规划后的新一轮会标记为修正重试。
        """
        if state.answer_status == "clarification_needed":
            plan_detail = "输入信息不足，未规划工具调用"
        elif state.plan:
            plan_detail = " → ".join(state.plan)
        elif state.tool_calls:
            plan_detail = "工具调用：" + "、".join(
                dict.fromkeys(record.tool_name for record in state.tool_calls)
            )
        else:
            plan_detail = "直接回答，无需工具"
        chain: list[dict[str, Any]] = [
            {
                "index": 0,
                "kind": "plan",
                "label": "规划",
                "detail": plan_detail,
                "status": "success" if (state.plan or state.tool_calls) else "skipped",
                "round": 0,
                "tool_index": None,
                "error_type": None,
                "latency_ms": None,
                "retry_after_error": False,
            }
        ]

        last_round: int | None = None
        round_had_error = False
        for tool_index, record in enumerate(state.tool_calls):
            if record.round != last_round:
                retry_after_error = round_had_error
                last_round = record.round
                round_had_error = False
            else:
                retry_after_error = False
            chain.append(
                {
                    "index": len(chain),
                    "kind": "tool",
                    "label": record.tool_name,
                    "detail": record.error_type or "调用成功",
                    "status": record.status,
                    "round": record.round,
                    "tool_index": tool_index,
                    "error_type": record.error_type,
                    "latency_ms": record.latency_ms,
                    "retry_after_error": retry_after_error,
                }
            )
            if record.status == "error":
                round_had_error = True

        terminal = self._terminal_chain_node(state)
        terminal["index"] = len(chain)
        chain.append(terminal)
        return chain

    def snapshot(self, state: AgentState) -> dict[str, Any]:
        """面向 API 的响应结构。"""
        evidence_items = self._evidence_items(state)
        return {
            "thread_id": state.thread_id,
            "query": state.query,
            "answer": state.answer,
            "status": state.answer_status,
            "finish_reason": state.finish_reason,
            "plan": state.plan,
            "tool_rounds": state.tool_rounds,
            "retry_counts": state.retry_counts,
            "tool_trace": [
                {
                    "tool": record.tool_name,
                    "arguments": record.arguments,
                    "status": record.status,
                    "error_type": record.error_type,
                    "latency_ms": record.latency_ms,
                    "round": record.round,
                    "result": self._result_preview(record.result),
                }
                for record in state.tool_calls
            ],
            "tool_chain": self._tool_chain(state),
            "evidence_count": len(evidence_items),
            "evidence": evidence_items,
            "grounding_score": round(state.grounding_score, 4),
            "unsupported_claim_count": len(state.unsupported_claims),
            "numeric_hallucination": state.numeric_hallucination,
            "approval_required": state.approval_required,
            "pending_approval": [
                {"tool": call.get("name"), "arguments": call.get("arguments", {})}
                for call in state.pending_approval
            ],
            "metrics": self._metrics(state),
        }

    @staticmethod
    def _metrics(state: AgentState) -> dict[str, Any]:
        """节点耗时与 LLM 用量的汇总，供前端"性能"面板与评测使用。"""
        metrics = state.metrics
        usage = list(metrics.llm_usage)
        return {
            "total_ms": metrics.total_ms,
            "llm_calls": len(usage),
            "llm_ms": round(sum(float(item.get("latency_ms") or 0) for item in usage), 2),
            "prompt_tokens": sum(int(item.get("prompt_tokens") or 0) for item in usage),
            "completion_tokens": sum(int(item.get("completion_tokens") or 0) for item in usage),
            "node_timings": list(metrics.node_timings),
            "llm_usage": usage,
        }
