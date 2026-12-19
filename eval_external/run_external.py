"""外部评测运行脚本（2026-12-19 已正式运行，见 eval_external/REPORT.md）。

与 benchmark/evaluate.py 使用相同的任务字段（id/query/expect_tools/
expect_status/expect_answer），额外读取 category 做分类统计。数据根目录指向
eval_external/home/，因此知识库与结构化数据集完全使用外部材料，
不依赖仓库自带 data/。

用法：
- Mock 全量：python eval_external/run_external.py --backend mock
- 正式评测（真实模型）：python eval_external/run_external.py --backend ollama
  结果写入 eval_external/report-<backend>.json，不覆盖 benchmark/ 的任何报告。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent_system.service import AgentService  # noqa: E402

REFUSAL_STATUSES = {"uncertain", "clarification_needed", "aborted"}


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="外部评测（未调参任务集）")
    parser.add_argument(
        "--backend",
        default=None,
        help="LLM 后端（mock/ollama/openai）；省略时读 AGENT_LLM_BACKEND，默认 mock",
    )
    parser.add_argument("--output", default=None, help="报告输出路径；省略时按后端自动选择")
    parser.add_argument("--limit", type=int, default=0, help="只评测前 N 条任务（0 表示全部）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.backend:
        os.environ["AGENT_LLM_BACKEND"] = args.backend
    backend = os.getenv("AGENT_LLM_BACKEND", "mock").lower()
    output = (
        Path(args.output).resolve()
        if args.output
        else HERE / f"report-{backend}.json"
    )

    tasks = json.loads((HERE / "tasks.json").read_text(encoding="utf-8"))
    if args.limit > 0:
        tasks = tasks[: args.limit]

    bench_dir = tempfile.TemporaryDirectory(prefix="agent-eval-external-")
    service = AgentService(
        root=HERE / "home", store_path=Path(bench_dir.name) / "eval_external.db"
    )

    details: list[dict] = []
    category_total: Counter[str] = Counter()
    category_ok: Counter[str] = Counter()
    latency_ms: list[float] = []
    try:
        for task in tasks:
            started = time.perf_counter()
            state = service.run(task["query"])
            elapsed_ms = (time.perf_counter() - started) * 1000
            latency_ms.append(elapsed_ms)

            actual_tools = list(dict.fromkeys(r.tool_name for r in state.tool_calls))
            patterns = task.get("expect_answer", [])
            status_ok = state.answer_status == task["expect_status"]
            answer_ok = (
                _matches(patterns, state.answer) if patterns else bool(state.answer.strip())
            )
            grounded_ok = state.answer_status != "answered" or len(state.evidence) > 0
            task_ok = status_ok and answer_ok and grounded_ok

            category = task.get("category", "uncategorized")
            category_total[category] += 1
            category_ok[category] += int(task_ok)
            # 真实模型全量可能跑几十分钟：逐题打印进度便于盯超时/卡死
            print(
                f"[{len(details) + 1}/{len(tasks)}] {task['id']} "
                f"{'OK' if task_ok else 'FAIL'} {state.answer_status} "
                f"{elapsed_ms / 1000:.1f}s",
                flush=True,
            )
            details.append(
                {
                    "id": task["id"],
                    "category": category,
                    "query": task["query"],
                    "expect_status": task["expect_status"],
                    "actual_status": state.answer_status,
                    "expect_tools": task["expect_tools"],
                    "actual_tools": actual_tools,
                    "tool_exact": sorted(actual_tools) == sorted(task["expect_tools"]),
                    "status_ok": status_ok,
                    "answer_ok": answer_ok,
                    "grounded_ok": grounded_ok,
                    "grounding_score": state.grounding_score,
                    "latency_ms": round(elapsed_ms, 1),
                    "task_ok": task_ok,
                    "answer": state.answer,
                }
            )
    finally:
        bench_dir.cleanup()

    total = len(details)
    answered = [d for d in details if d["actual_status"] == "answered"]
    refusal_expected = [d for d in details if d["expect_status"] in REFUSAL_STATUSES]
    by_category: dict[str, dict] = defaultdict(dict)
    for category in sorted(category_total):
        by_category[category] = {
            "total": category_total[category],
            "success": category_ok[category],
        }
    report = {
        "backend": backend,
        "total": total,
        "task_success": sum(d["task_ok"] for d in details),
        "task_success_rate": round(sum(d["task_ok"] for d in details) / total, 4)
        if total
        else 0,
        "tool_selection_accuracy": round(
            sum(d["tool_exact"] for d in details) / total, 4
        )
        if total
        else 0,
        "refusal_accuracy": round(
            sum(d["status_ok"] for d in refusal_expected) / len(refusal_expected), 4
        )
        if refusal_expected
        else None,
        "grounded_answer_rate": round(
            sum(d["grounded_ok"] for d in answered) / len(answered), 4
        )
        if answered
        else None,
        "avg_grounding_score": round(
            sum(d["grounding_score"] for d in answered) / len(answered), 4
        )
        if answered
        else None,
        "avg_latency_ms": round(sum(latency_ms) / len(latency_ms), 1)
        if latency_ms
        else None,
        "by_category": dict(by_category),
        "details": details,
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"backend={backend} total={total} success={report['task_success']} "
        f"report={output}"
    )


if __name__ == "__main__":
    main()
