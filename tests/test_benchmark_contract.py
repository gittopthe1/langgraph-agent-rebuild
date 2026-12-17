"""评测集契约测试：每个任务都必须满足状态、答案与工具三方面预期。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from agent_system.service import AgentService

ROOT = Path(__file__).resolve().parent.parent
TASKS = json.loads((ROOT / "benchmark" / "tasks.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def service() -> AgentService:
    return AgentService(store_path=":memory:")


@pytest.mark.parametrize("task", TASKS, ids=[task["id"] for task in TASKS])
def test_task_meets_contract(task, service):
    state = service.run(task["query"])

    assert state.answer_status == task["expect_status"]
    assert any(re.search(pattern, state.answer) for pattern in task["expect_answer"])
    if state.answer_status == "answered":
        assert state.evidence
    assert set(record.tool_name for record in state.tool_calls) == set(task["expect_tools"])


def _isolated_benchmark(tmp_path, monkeypatch, backend: str | None) -> object:
    """把评测脚本指向临时目录，并固定后端环境变量，避免测试间互相污染。"""
    import benchmark.evaluate as evaluate

    monkeypatch.setattr(evaluate, "AUTHORITATIVE_REPORT", tmp_path / "report.json")
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setenv("AGENT_LLM_BACKEND", backend or "mock")
    (tmp_path / "benchmark").mkdir()
    (tmp_path / "benchmark" / "tasks.json").write_text(
        (ROOT / "benchmark" / "tasks.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    return evaluate


def test_real_backend_report_never_overwrites_authoritative_report(tmp_path, monkeypatch):
    """真实模型的评测结果写到 report-<backend>.json，权威的 report.json 不受影响。"""
    evaluate = _isolated_benchmark(tmp_path, monkeypatch, "mock")
    before = (ROOT / "benchmark" / "report.json").read_bytes()

    # 只验证"后端名决定输出路径"，因此不真的去连 Ollama：换一个不存在的后端名，
    # 评测脚本会降级到 Mock，但输出路径仍按后端名区分。
    evaluate.main(["--backend", "not-a-real-backend", "--limit", "1"])

    assert (tmp_path / "benchmark" / "report-not-a-real-backend.json").exists()
    assert not (tmp_path / "benchmark" / "report.json").exists()
    assert (ROOT / "benchmark" / "report.json").read_bytes() == before


def test_backend_flag_sets_environment_for_the_run(tmp_path, monkeypatch):
    evaluate = _isolated_benchmark(tmp_path, monkeypatch, "mock")

    evaluate.main(["--backend", "not-a-real-backend", "--limit", "1"])

    report = json.loads(
        (tmp_path / "benchmark" / "report-not-a-real-backend.json").read_text(encoding="utf-8")
    )
    assert report["summary"]["backend"] == "not-a-real-backend"
    assert report["summary"]["total_tasks"] == 1


def test_mock_report_goes_to_authoritative_path(tmp_path, monkeypatch):
    evaluate = _isolated_benchmark(tmp_path, monkeypatch, "mock")

    evaluate.main(["--limit", "2"])

    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["summary"]["backend"] == "mock"
    assert report["summary"]["total_tasks"] == 2
    assert report["summary"]["avg_llm_calls"] > 0


def test_explicit_output_overrides_backend_naming(tmp_path, monkeypatch):
    evaluate = _isolated_benchmark(tmp_path, monkeypatch, "mock")
    target = tmp_path / "custom" / "out.json"

    evaluate.main(["--output", str(target), "--limit", "1"])

    assert target.exists()
    assert not (tmp_path / "report.json").exists()
