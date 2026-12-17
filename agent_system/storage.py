"""SQLite 执行记录持久化。"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .state import AgentState


class ExecutionStore:
    """保存任务输入、工具轨迹与最终输出，支持按 thread_id 续跑。"""

    def __init__(self, db_path: str | Path) -> None:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_schema()
        try:
            retention_days = int(os.getenv("AGENT_RETENTION_DAYS", "0"))
        except ValueError:
            retention_days = 0
        if retention_days > 0:
            self.prune(retention_days)

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            # 跨进程写入时等待锁，而不是立刻抛 database is locked
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executions (
                    thread_id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    answer TEXT,
                    status TEXT,
                    created_at REAL,
                    updated_at REAL
                )
                """
            )
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_executions_updated_at ON executions(updated_at)"
            )
            # 简单的 schema 版本位，后续字段变更可在此追加迁移
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version < 1:
                self.conn.execute("PRAGMA user_version=1")
            self.conn.commit()

    def save(self, state: AgentState) -> None:
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO executions (thread_id, query, state_json, answer, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    query=excluded.query,
                    state_json=excluded.state_json,
                    answer=excluded.answer,
                    status=excluded.status,
                    updated_at=excluded.updated_at
                """,
                (
                    state.thread_id,
                    state.query,
                    state.model_dump_json(),
                    state.answer,
                    state.answer_status,
                    state.created_at,
                    state.updated_at,
                ),
            )
            self.conn.commit()

    def load(self, thread_id: str) -> AgentState | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT state_json FROM executions WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        if not row:
            return None
        return AgentState.model_validate_json(row["state_json"])

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT thread_id, query, answer, status, created_at, updated_at
                FROM executions ORDER BY updated_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT status, COUNT(*) AS count FROM executions GROUP BY status"
            ).fetchall()
        by_status = {(row["status"] or "unknown"): row["count"] for row in rows}
        return {
            "total": sum(by_status.values()),
            "answered": by_status.get("answered", 0),
            "by_status": by_status,
        }

    def delete(self, thread_id: str) -> bool:
        """删除一条执行记录，返回是否真的删掉了。"""
        with self._lock:
            cursor = self.conn.execute("DELETE FROM executions WHERE thread_id = ?", (thread_id,))
            self.conn.commit()
        return cursor.rowcount > 0

    def ping(self) -> bool:
        """轻量连通性检查：数据库可读即返回 True，异常由调用方处理。"""
        with self._lock:
            self.conn.execute("SELECT 1").fetchone()
        return True

    def prune(self, retention_days: float) -> int:
        """删除超过保留期的执行记录，返回删除条数。"""
        cutoff = time.time() - retention_days * 86400
        with self._lock:
            cursor = self.conn.execute("DELETE FROM executions WHERE updated_at < ?", (cutoff,))
            self.conn.commit()
        return cursor.rowcount

    def close(self) -> None:
        with self._lock:
            self.conn.close()
