"""FastAPI 服务：统一请求/响应结构，记录任务输入、工具轨迹与输出。"""

from __future__ import annotations

import json
import logging
import os
import queue
import secrets
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from . import __version__
from .service import AgentService

APP_VERSION = __version__
logger = logging.getLogger("agent_system.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(os.getenv("AGENT_LOG_LEVEL", "INFO").upper())


class RunRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, max_length=64)
    extra_context: str = Field(default="", max_length=2000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=12)
    # 人工确认：传入待执行工具名列表以继续；传空列表表示拒绝
    approve_tools: list[str] | None = Field(default=None, max_length=16)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query 不能为空白")
        return value


class RunResponse(BaseModel):
    thread_id: str
    query: str
    answer: str
    status: str
    finish_reason: str
    plan: list[str]
    tool_rounds: int
    retry_counts: dict[str, int]
    tool_trace: list[dict[str, Any]]
    tool_chain: list[dict[str, Any]] = Field(default_factory=list)
    evidence_count: int
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    grounding_score: float
    unsupported_claim_count: int
    numeric_hallucination: bool
    approval_required: bool
    pending_approval: list[dict[str, Any]]
    metrics: dict[str, Any] = Field(default_factory=dict)


app = FastAPI(title="LangGraph 多工具 Agent 服务", version=APP_VERSION)
STATIC_DIR = Path(__file__).resolve().parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_service: AgentService | None = None
_service_lock = threading.Lock()


def get_service() -> AgentService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                try:
                    _service = AgentService()
                except Exception as exc:  # noqa: BLE001
                    raise HTTPException(
                        status_code=503, detail=f"Agent 服务未就绪: {exc}"
                    ) from exc
    return _service


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """设置 AGENT_API_KEY 后启用简单鉴权；未设置时保持本地开放。"""
    expected = os.getenv("AGENT_API_KEY", "")
    if expected and not secrets.compare_digest(x_api_key or "", expected):
        raise HTTPException(status_code=401, detail="缺少或错误的 X-API-Key")


@app.middleware("http")
async def request_context(request: Request, call_next: Any) -> Any:
    """为每个请求生成 request_id，并记录结构化访问日志。

    异常也在这里兜底：记录完整堆栈后返回统一 500，避免把内部异常文本
    暴露给客户端，同时保证响应仍带 X-Request-ID。
    """
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        logger.exception(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                },
                ensure_ascii=False,
            )
        )
        response = JSONResponse(
            status_code=500,
            content={"detail": "内部错误，请稍后重试", "request_id": request_id},
        )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    logger.info(
        json.dumps(
            {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
            ensure_ascii=False,
        )
    )
    return response


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=503, detail="前端资源缺失，请重新安装项目")
    return FileResponse(page)


@app.get("/evidence", include_in_schema=False)
def evidence_page() -> FileResponse:
    page = STATIC_DIR / "evidence.html"
    if not page.exists():
        raise HTTPException(status_code=503, detail="证据查看器资源缺失，请重新安装项目")
    return FileResponse(page)


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "version": APP_VERSION,
        "llm_backend": os.getenv("AGENT_LLM_BACKEND", "mock").lower(),
    }


@app.get("/ready")
def ready() -> dict[str, str]:
    """就绪检查：确认数据库可读、知识库目录存在。"""
    service = get_service()
    try:
        service.store.ping()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="数据库不可用") from exc
    if not service.knowledge_dir.is_dir():
        raise HTTPException(status_code=503, detail="知识库目录不可用")
    return {"status": "ready"}


@app.post("/run", response_model=RunResponse, dependencies=[Depends(require_api_key)])
def run(req: RunRequest) -> RunResponse:
    service = get_service()
    try:
        state = service.run(
            query=req.query,
            thread_id=req.thread_id,
            extra_context=req.extra_context,
            history=req.history,
            approve_tools=req.approve_tools,
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("任务执行失败 thread_id=%s", req.thread_id)
        # 不把内部异常文本返回给客户端，详细堆栈只进服务端日志
        raise HTTPException(status_code=500, detail="任务执行失败，请稍后重试") from exc
    return RunResponse(**service.snapshot(state))


@app.post("/run/stream", dependencies=[Depends(require_api_key)])
def run_stream(req: RunRequest) -> StreamingResponse:
    """NDJSON 流式执行：每个节点完成时立即推送一行进度，最后一行是完整结果。

    真实模型一次任务要几十秒，同步 /run 会让前端一直转圈；这里把图执行放到
    工作线程，主线程边等边把事件写给浏览器。
    """
    service = get_service()
    events: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=256)
    cancel = threading.Event()

    def produce() -> None:
        try:
            for event in service.run_stream(
                query=req.query,
                thread_id=req.thread_id,
                extra_context=req.extra_context,
                history=req.history,
                approve_tools=req.approve_tools,
            ):
                if cancel.is_set():
                    break
                if event.get("node") == "__end__":
                    # 最终状态太大，放进队列前先落库，避免占用有界队列
                    event = {
                        "node": "__end__",
                        "phase": "done",
                        "result": service.snapshot(event["state"]),
                    }
                events.put(event)
        except Exception:  # noqa: BLE001
            logger.exception("流式任务执行失败 thread_id=%s", req.thread_id)
            events.put({"node": "__error__", "phase": "done", "detail": "任务执行失败，请稍后重试"})
        finally:
            events.put(None)

    def lines() -> Iterator[bytes]:
        worker = threading.Thread(target=produce, name="agent-run-stream", daemon=True)
        worker.start()
        try:
            while True:
                try:
                    event = events.get(timeout=5.0)
                except queue.Empty:
                    # 心跳行：保持连接，避免代理把长时间无输出的连接当作超时断开
                    yield b'{"node":"__ping__"}\n'
                    continue
                if event is None:
                    break
                yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        finally:
            cancel.set()
            worker.join(timeout=5.0)

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/history", dependencies=[Depends(require_api_key)])
def history(limit: int = Query(20, ge=1, le=100)) -> list[dict[str, Any]]:
    return get_service().store.list(limit)


@app.get("/executions/{thread_id}", dependencies=[Depends(require_api_key)])
def execution(thread_id: str) -> dict[str, Any]:
    service = get_service()
    state = service.store.load(thread_id)
    if state is None:
        raise HTTPException(status_code=404, detail="执行记录不存在")
    payload = service.snapshot(state)
    payload["history"] = state.history[-12:]
    payload["updated_at"] = state.updated_at
    return payload


@app.delete("/executions/{thread_id}", dependencies=[Depends(require_api_key)])
async def delete_execution(thread_id: str) -> dict[str, Any]:
    """删除一条执行记录（含多轮历史）。删除操作走线程池，不阻塞事件循环。"""
    service = get_service()
    deleted = await run_in_threadpool(service.delete, thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="执行记录不存在")
    return {"deleted": True, "thread_id": thread_id}


@app.get("/documents/{file_name:path}", dependencies=[Depends(require_api_key)])
def document(file_name: str) -> dict[str, Any]:
    service = get_service()
    root = service.knowledge_dir.resolve()
    path = (root / file_name).resolve()
    # 允许子目录，但必须仍在知识库根目录内
    if path != root and root not in path.parents:
        raise HTTPException(status_code=404, detail="文档不存在")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="文档不存在")
    text = path.read_text(encoding="utf-8")
    return {"file": file_name, "text": text, "size": len(text)}


@app.get("/stats", dependencies=[Depends(require_api_key)])
def stats() -> dict[str, Any]:
    return get_service().store.stats()


@app.get(
    "/metrics",
    response_class=PlainTextResponse,
    dependencies=[Depends(require_api_key)],
)
def metrics() -> str:
    """Prometheus 文本格式的最小指标集，便于直接接入监控。"""
    service = get_service()
    data = service.store.stats()
    lines = [
        "# HELP agent_executions_total 按状态统计的执行记录数",
        "# TYPE agent_executions_total counter",
    ]
    for status, count in sorted(data["by_status"].items()):
        lines.append(f'agent_executions_total{{status="{status}"}} {count}')
    lines.append(f"agent_executions_total {data['total']}")
    return "\n".join(lines) + "\n"
