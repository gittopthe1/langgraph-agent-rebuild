"""评测脚本：同时检查状态、答案相关性、证据支撑、工具选择与异常处理。

指标口径：
- task_success：状态符合预期、答案命中期望模式、且 answered 时必须有证据；
- status_accuracy：回答状态（answered/uncertain/aborted/clarification_needed）是否判对；
- tool_selection_accuracy：实际调用过的工具集合与期望集合完全一致；
- grounded_answer_rate：answered 的任务中带证据的比例；
- avg_grounding_score：answered 任务中，句子被证据支撑的平均比例；
- error_handling_rate：出现工具错误的 5 个任务是否给出明确失败说明而非编造答案；
- avg_run_ms / avg_llm_calls / avg_tokens：运行时开销，来自图里记录的运行时度量。

用法：
- 默认（Mock）：python benchmark/evaluate.py            → 写 benchmark/report.json
- 真实模型：    python benchmark/evaluate.py --backend ollama
              → 写 benchmark/report-ollama.json，绝不覆盖权威的 report.json
- 其他：--output 指定输出文件，--limit 只跑前 N 条做冒烟。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent_system.service import AgentService  # noqa: E402

AUTHORITATIVE_REPORT = ROOT / "benchmark" / "report.json"


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agent 评测")
    parser.add_argument(
        "--backend",
        default=None,
        help="LLM 后端（mock/ollama/openai）；省略时读 AGENT_LLM_BACKEND，默认 mock",
    )
    parser.add_argument("--output", default=None, help="报告输出路径；省略时按后端自动选择")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 条任务（0 表示全部）")
    return parser.parse_args(argv)


def _resolve_output(backend: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    if backend == "mock":
        return AUTHORITATIVE_REPORT
    # tasks.json 的期望值与 Mock 规则共同编写，真实模型的分数不能覆盖权威报告
    return ROOT / "benchmark" / f"report-{backend}.json"


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.backend:
        os.environ["AGENT_LLM_BACKEND"] = args.backend
    backend = os.getenv("AGENT_LLM_BACKEND", "mock").lower()
    output = _resolve_output(backend, args.output)
    if backend != "mock":
        print(
            "提示：tasks.json 的期望值与 Mock 规则共同编写，真实模型的结果仅作参考，需人工复核。",
            file=sys.stderr,
        )

    tasks = json.loads((ROOT / "benchmark" / "tasks.json").read_text(encoding="utf-8"))
    if args.limit > 0:
        tasks = tasks[: args.limit]
    # 评测写入临时库，避免把任务记录堆进真实运行库 data/agent.db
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
    run_ms_total = 0.0
    llm_calls_total = 0
    tokens_total = 0
    details: list[dict] = []

    try:
        for index, task in enumerate(tasks, 1):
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

            metrics = service.snapshot(state)["metrics"]
            run_ms_total += metrics["total_ms"]
            llm_calls_total += metrics["llm_calls"]
            tokens_total += metrics["prompt_tokens"] + metrics["completion_tokens"]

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
                    "run_ms": metrics["total_ms"],
                    "llm_calls": metrics["llm_calls"],
                }
            )
            print(
                f"[{index}/{len(tasks)}] {task['id']} {'OK ' if task_ok else 'FAIL'} "
                f"{state.answer_status} tools={actual_tools} {metrics['total_ms']:.0f}ms",
                file=sys.stderr,
                flush=True,
            )
    finally:
        service.store.close()
        bench_dir.cleanup()

    total = len(tasks)
    report = {
        "total_tasks": total,
        "success": success,
        "success_rate": round(success / total, 4) if total else 0.0,
        "status_accuracy": round(status_ok_count / total, 4) if total else 0.0,
        "answer_accuracy": round(answer_ok_count / total, 4) if total else 0.0,
        "tool_selection_exact": tool_exact,
        "tool_selection_accuracy": round(tool_exact / total, 4) if total else 0.0,
        "avg_tool_calls": round(total_calls / total, 2) if total else 0.0,
        "avg_tool_latency_ms": round(total_latency / total_calls, 2) if total_calls else 0.0,
        "grounded_answer_rate": round(grounded_answered / answered_total, 4) if answered_total else 0.0,
        "avg_grounding_score": round(grounding_total / answered_total, 4) if answered_total else 0.0,
        "grounding_failures": grounding_failures,
        "numeric_hallucinations": numeric_hallucinations,
        "error_tasks": error_tasks,
        "error_handled": error_handled,
        "error_handling_rate": round(error_handled / error_tasks, 4) if error_tasks else 0.0,
        "false_answer_count": false_answers,
        "avg_run_ms": round(run_ms_total / total, 2) if total else 0.0,
        "avg_llm_calls": round(llm_calls_total / total, 2) if total else 0.0,
        "avg_tokens": round(tokens_total / total, 2) if total else 0.0,
        "backend": backend,
        "model": os.getenv("AGENT_LLM_MODEL", ""),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"summary": report, "details": details}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"报告已写入 {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
