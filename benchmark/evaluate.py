"""评测脚本：同时检查状态、答案相关性、证据支撑、工具选择与异常处理。

指标口径：
- task_success：状态符合预期、答案命中期望模式、且 answered 时必须有证据；
- status_accuracy：回答状态（answered/uncertain/aborted/clarification_needed）是否判对；
- tool_selection_accuracy：实际调用过的工具集合与期望集合完全一致；
- grounded_answer_rate：answered 的任务中带证据的比例；
- avg_grounding_score：answered 任务中，句子被证据支撑的平均比例；
- error_handling_rate：出现工具错误的 5 个任务是否给出明确失败说明而非编造答案。
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_system.service import AgentService  # noqa: E402


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def main() -> None:
    tasks = json.loads((ROOT / "benchmark" / "tasks.json").read_text(encoding="utf-8"))
    backend = os.getenv("AGENT_LLM_BACKEND", "mock").lower()
    if backend != "mock":
        print(
            "提示：tasks.json 的期望值与 Mock 规则共同编写，真实模型的结果仅作参考，需人工复核。",
            file=sys.stderr,
        )
    # 评测写入临时库，避免把 24 条任务记录堆进真实运行库 data/agent.db
    bench_dir = tempfile.TemporaryDirectory(prefix="agent-bench-")
    service = AgentService(store_path=Path(bench_dir.name) / "benchmark.db")

    success = 0
    status_ok_count = 0
    answer_ok_count = 0
    answered_total = 0
    grounded_answered = 0
    tool_exact = 0
    total_calls = 0
    total_latency = 0.0
    error_tasks = 0
    error_handled = 0
    false_answers = 0
    grounding_total = 0.0
    grounding_failures = 0
    numeric_hallucinations = 0
    details: list[dict] = []

    for task in tasks:
        state = service.run(task["query"])
        actual_tools = list(dict.fromkeys(record.tool_name for record in state.tool_calls))
        expect_tools = task["expect_tools"]
        expect_status = task["expect_status"]
        patterns = task.get("expect_answer", [])

        status_ok = state.answer_status == expect_status
        answer_ok = _matches(patterns, state.answer) if patterns else bool(state.answer.strip())
        grounded_ok = state.answer_status != "answered" or len(state.evidence) > 0
        grounding_ok = state.answer_status != "answered" or state.grounding_score >= 0.5
        task_ok = status_ok and answer_ok and grounded_ok and grounding_ok

        success += int(task_ok)
        status_ok_count += int(status_ok)
        answer_ok_count += int(answer_ok)
        if state.answer_status == "answered":
            answered_total += 1
            grounded_answered += int(len(state.evidence) > 0)
            grounding_total += state.grounding_score
            grounding_failures += int(state.grounding_score < 0.5)
            numeric_hallucinations += int(state.numeric_hallucination)
        if expect_status != "answered" and state.answer_status == "answered":
            false_answers += 1

        exact = set(actual_tools) == set(expect_tools)
        tool_exact += int(exact)
        total_calls += len(state.tool_calls)
        total_latency += sum(record.latency_ms for record in state.tool_calls)

        had_error = any(record.status == "error" for record in state.tool_calls)
        error_tasks += int(had_error)
        error_handled += int(had_error and task_ok)

        details.append(
            {
                "id": task["id"],
                "query": task["query"],
                "actual_tools": actual_tools,
                "expect_tools": expect_tools,
                "status": state.answer_status,
                "expect_status": expect_status,
                "answer": state.answer[:200],
                "evidence_count": len(state.evidence),
                "steps": len(state.tool_calls),
                "status_ok": status_ok,
                "answer_ok": answer_ok,
                "grounded_ok": grounded_ok,
                "grounding_score": round(state.grounding_score, 4),
                "grounding_ok": grounding_ok,
                "numeric_hallucination": state.numeric_hallucination,
                "completed": task_ok,
                "tool_exact": exact,
                "had_error": had_error,
            }
        )

    total = len(tasks)
    report = {
        "total_tasks": total,
        "success": success,
        "success_rate": round(success / total, 4),
        "status_accuracy": round(status_ok_count / total, 4),
        "answer_accuracy": round(answer_ok_count / total, 4),
        "tool_selection_exact": tool_exact,
        "tool_selection_accuracy": round(tool_exact / total, 4),
        "avg_tool_calls": round(total_calls / total, 2),
        "avg_tool_latency_ms": round(total_latency / total_calls, 2) if total_calls else 0.0,
        "grounded_answer_rate": round(grounded_answered / answered_total, 4) if answered_total else 0.0,
        "avg_grounding_score": round(grounding_total / answered_total, 4) if answered_total else 0.0,
        "grounding_failures": grounding_failures,
        "numeric_hallucinations": numeric_hallucinations,
        "error_tasks": error_tasks,
        "error_handled": error_handled,
        "error_handling_rate": round(error_handled / error_tasks, 4) if error_tasks else 0.0,
        "false_answer_count": false_answers,
        "backend": backend,
    }

    output = ROOT / "benchmark" / "report.json"
    output.write_text(
        json.dumps({"summary": report, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    service.store.close()
    bench_dir.cleanup()


if __name__ == "__main__":
    main()
