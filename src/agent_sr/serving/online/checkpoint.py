import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from time import time
from typing import Any

from ...schemas import AgentState, ShoppingTask


class CheckpointNotFoundError(KeyError):
    pass


class CheckpointConflictError(RuntimeError):
    pass


class SQLiteCheckpointer:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            # WAL 让读者在写入期间仍能读取已提交的快照。
            # 每个连接最多等待写锁三秒，避免短暂竞争立即报数据库被锁。
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY, version INTEGER NOT NULL,
                    status TEXT NOT NULL, task_json TEXT NOT NULL,
                    state_json TEXT NOT NULL, updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency_records (
                    session_id TEXT NOT NULL, idempotency_key TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    PRIMARY KEY (session_id, idempotency_key)
                );
            """)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute("PRAGMA busy_timeout=3000")
            yield db

    def save_clarified(self, session_id: str, task: ShoppingTask, state: AgentState) -> int:
        with self._connect() as db:
            db.execute("""
                INSERT INTO sessions (session_id, version, status, task_json, state_json, updated_at)
                VALUES (?, 1, 'WAITING_USER', ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET version=version+1, status='WAITING_USER',
                    task_json=excluded.task_json, state_json=excluded.state_json,
                    updated_at=excluded.updated_at
            """, (session_id, task.model_dump_json(), state.model_dump_json(), time()))
            return db.execute("SELECT version FROM sessions WHERE session_id=?", (session_id,)).fetchone()[0]

    def claim_resume(
        self, session_id: str, expected_version: int, max_budget_cents: int,
        idempotency_key: str | None = None,
    ) -> tuple[str, ShoppingTask | None, list[dict[str, Any]] | None]:
        # 会话与幂等键共同标识一次请求，完成时将 SSE 帧与状态一并提交。
        # 网络重试直接回放原帧，竞争失败后再查一次，避免漏掉刚提交的结果。
        def replay():
            if idempotency_key:
                row = db.execute("SELECT response_json FROM idempotency_records "
                                 "WHERE session_id=? AND idempotency_key=?",
                                 (session_id, idempotency_key)).fetchone()
                if row:
                    return "REPLAYED", None, json.loads(row[0])

        with self._connect() as db:
            if cached := replay():
                return cached
            if db.execute("SELECT 1 FROM sessions WHERE session_id=?", (session_id,)).fetchone() is None:
                raise CheckpointNotFoundError(session_id)
            # 在同一条更新中校验版本和等待状态，并原子递增版本。
            # 仅 rowcount == 1 的调用者获得执行权，无需分布式锁即可保证至多一个赢家。
            cursor = db.execute("""
                UPDATE sessions SET status='RUNNING', version=version+1, updated_at=?
                WHERE session_id=? AND version=? AND status='WAITING_USER'
            """, (time(), session_id, expected_version))
            if cursor.rowcount != 1:
                if cached := replay():
                    return cached
                raise CheckpointConflictError(f"conflict on {session_id} v{expected_version}")
            row = db.execute("SELECT task_json FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            task = ShoppingTask.model_validate_json(row[0])
            hc = task.hard_constraints.model_copy(update={"max_budget_cents": max_budget_cents})
            return "CLAIMED", ShoppingTask(**{**task.model_dump(), "hard_constraints": hc}), None

    def complete_resume(self, session_id: str, final_state: AgentState,
                        events: list[dict[str, Any]], idempotency_key: str | None = None) -> None:
        status = "WAITING_USER" if final_state.termination_reason == "clarify" else "COMPLETED"
        with self._connect() as db:
            db.execute("UPDATE sessions SET status=?, state_json=?, updated_at=? WHERE session_id=?",
                       (status, final_state.model_dump_json(), time(), session_id))
            if idempotency_key:
                db.execute("INSERT OR REPLACE INTO idempotency_records VALUES (?, ?, ?)",
                           (session_id, idempotency_key, json.dumps(events, ensure_ascii=False)))

    def fail_resume(self, session_id: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE sessions SET status='WAITING_USER', updated_at=? "
                       "WHERE session_id=? AND status='RUNNING'", (time(), session_id))

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT version, status, state_json FROM sessions WHERE session_id=?",
                             (session_id,)).fetchone()
        if row is None:
            return None
        state = AgentState.model_validate_json(row[2])
        return dict(session_id=session_id, version=row[0], status=row[1],
                    termination_reason=state.termination_reason, selected_local_ids=state.selected_local_ids)
