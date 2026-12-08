"""SQLite persistence repository for ZETRO tasks, events, and approvals."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import uuid

from tasks.models import (
    TaskApproval,
    TaskEvent,
    TaskMemoryRecord,
    TaskPlan,
    TaskRecord,
    TaskStatus,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_request(text: str) -> str:
    """Normalize a user request for duplicate detection."""
    return re.sub(r"\s+", " ", text.strip()).lower()


class SQLiteTaskRepository:
    """Dedicated SQLite repository for tasks, separate from conversation memory."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    original_request TEXT NOT NULL,
                    normalized_request TEXT NOT NULL,
                    description TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'text',
                    status TEXT NOT NULL,
                    progress_percent INTEGER,
                    current_activity TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT '',
                    model TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    final_result TEXT,
                    error_details TEXT,
                    final_report TEXT,
                    hidden_from_active INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    status TEXT,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    action_name TEXT NOT NULL,
                    action_detail TEXT NOT NULL,
                    decision TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_plans (
                    task_id TEXT PRIMARY KEY REFERENCES tasks(id) ON DELETE CASCADE,
                    plan_json TEXT NOT NULL,
                    checkpoint_step INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    request TEXT NOT NULL,
                    objective TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    result_summary TEXT NOT NULL DEFAULT '',
                    file_refs_json TEXT NOT NULL DEFAULT '[]',
                    user_corrections TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=row["id"],
            title=row["title"],
            original_request=row["original_request"],
            description=row["description"],
            source=row["source"],
            status=row["status"],
            progress_percent=row["progress_percent"],
            current_activity=row["current_activity"],
            provider=row["provider"],
            model=row["model"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            final_result=row["final_result"],
            error_details=row["error_details"],
            final_report=row["final_report"],
            hidden_from_active=bool(row["hidden_from_active"]),
        )

    def create_task(
        self,
        title: str,
        original_request: str,
        description: str,
        source: str,
        provider: str,
        model: str,
    ) -> TaskRecord:
        task_id = f"TSK-{uuid.uuid4().hex[:8].upper()}"
        now = utc_now_iso()
        norm = normalize_request(original_request)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, title, original_request, normalized_request, description,
                    source, status, progress_percent, current_activity,
                    provider, model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    title,
                    original_request,
                    norm,
                    description,
                    source,
                    TaskStatus.QUEUED,
                    "Queued for execution",
                    provider,
                    model,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO task_events (task_id, event_type, status, message, created_at)
                VALUES (?, 'STATUS', ?, ?, ?)
                """,
                (task_id, TaskStatus.QUEUED, f"Task created from {source}", now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row)

    def find_active_duplicate(self, original_request: str) -> TaskRecord | None:
        norm = normalize_request(original_request)
        placeholders = ",".join("?" for _ in TaskStatus.ACTIVE_SET)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM tasks
                WHERE normalized_request = ? AND status IN ({placeholders})
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (norm, *sorted(TaskStatus.ACTIVE_SET)),
            ).fetchone()
            return self._row_to_task(row) if row is not None else None

    def get_task(self, task_id: str) -> TaskRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row is not None else None

    def list_tasks(self, include_hidden: bool = False) -> list[TaskRecord]:
        query = "SELECT * FROM tasks"
        if not include_hidden:
            query += " WHERE hidden_from_active = 0"
        query += " ORDER BY created_at DESC, rowid DESC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
            return [self._row_to_task(r) for r in rows]

    def update_task_status(
        self,
        task_id: str,
        status: str,
        activity: str = "",
        progress_percent: int | None = None,
        provider: str | None = None,
        model: str | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        final_result: str | None = None,
        error_details: str | None = None,
        final_report: str | None = None,
        event_message: str | None = None,
        event_type: str = "STATUS",
    ) -> TaskRecord | None:
        now = utc_now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if existing is None:
                return None

            conn.execute(
                """
                UPDATE tasks SET
                    status = ?,
                    progress_percent = ?,
                    current_activity = ?,
                    provider = COALESCE(?, provider),
                    model = COALESCE(?, model),
                    started_at = COALESCE(?, started_at),
                    completed_at = COALESCE(?, completed_at),
                    final_result = COALESCE(?, final_result),
                    error_details = COALESCE(?, error_details),
                    final_report = COALESCE(?, final_report)
                WHERE id = ?
                """,
                (
                    status,
                    progress_percent,
                    activity or existing["current_activity"],
                    provider,
                    model,
                    started_at,
                    completed_at,
                    final_result,
                    error_details,
                    final_report,
                    task_id,
                ),
            )
            msg = event_message or activity or f"Status transitioned to {status}"
            conn.execute(
                """
                INSERT INTO task_events (task_id, event_type, status, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, event_type, status, msg, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row)

    def add_event(
        self,
        task_id: str,
        event_type: str,
        message: str,
        status: str | None = None,
    ) -> TaskEvent:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_events (task_id, event_type, status, message, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (task_id, event_type, status, message, now),
            )
            conn.commit()
            return TaskEvent(
                id=int(cur.lastrowid),
                task_id=task_id,
                event_type=event_type,
                status=status,
                message=message,
                created_at=now,
            )

    def list_events(self, task_id: str) -> list[TaskEvent]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM task_events WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
            return [
                TaskEvent(
                    id=r["id"],
                    task_id=r["task_id"],
                    event_type=r["event_type"],
                    status=r["status"],
                    message=r["message"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def create_approval(
        self,
        task_id: str,
        action_name: str,
        action_detail: str,
    ) -> TaskApproval:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_approvals (task_id, action_name, action_detail, decision, created_at)
                VALUES (?, ?, ?, 'PENDING', ?)
                """,
                (task_id, action_name, action_detail, now),
            )
            conn.execute(
                """
                INSERT INTO task_events (task_id, event_type, status, message, created_at)
                VALUES (?, 'PERMISSION', ?, ?, ?)
                """,
                (
                    task_id,
                    TaskStatus.WAITING_FOR_APPROVAL,
                    f"Approval requested: {action_name} ({action_detail})",
                    now,
                ),
            )
            conn.commit()
            return TaskApproval(
                id=int(cur.lastrowid),
                task_id=task_id,
                action_name=action_name,
                action_detail=action_detail,
                decision="PENDING",
                created_at=now,
                decided_at=None,
            )

    def resolve_approval(self, approval_id: int, approved: bool) -> TaskApproval | None:
        now = utc_now_iso()
        decision = "APPROVED" if approved else "DENIED"
        with self._connect() as conn:
            conn.execute(
                "UPDATE task_approvals SET decision = ?, decided_at = ? WHERE id = ?",
                (decision, now, approval_id),
            )
            row = conn.execute(
                "SELECT * FROM task_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                """
                INSERT INTO task_events (task_id, event_type, status, message, created_at)
                VALUES (?, 'PERMISSION', NULL, ?, ?)
                """,
                (row["task_id"], f"Approval {decision}: {row['action_name']}", now),
            )
            conn.commit()
            return TaskApproval(
                id=row["id"],
                task_id=row["task_id"],
                action_name=row["action_name"],
                action_detail=row["action_detail"],
                decision=row["decision"],
                created_at=row["created_at"],
                decided_at=row["decided_at"],
            )

    def list_approvals(self, task_id: str) -> list[TaskApproval]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM task_approvals WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
            return [
                TaskApproval(
                    id=r["id"],
                    task_id=r["task_id"],
                    action_name=r["action_name"],
                    action_detail=r["action_detail"],
                    decision=r["decision"],
                    created_at=r["created_at"],
                    decided_at=r["decided_at"],
                )
                for r in rows
            ]

    def hide_completed_from_active(self) -> int:
        """Hide COMPLETED/CANCELLED tasks from active view without deleting history."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE tasks SET hidden_from_active = 1
                WHERE status IN (?, ?) AND hidden_from_active = 0
                """,
                (TaskStatus.COMPLETED, TaskStatus.CANCELLED),
            )
            conn.commit()
            return int(cur.rowcount)

    def delete_task(self, task_id: str) -> bool:
        """Permanently delete a task and its events/approvals from SQLite."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            conn.commit()
            return cur.rowcount > 0

    def clear_all_tasks(self) -> int:
        """Permanently delete all task records and their cascaded events/approvals."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM tasks")
            conn.commit()
            return int(cur.rowcount)

    def save_plan(self, plan: TaskPlan, checkpoint_step: int = 0) -> None:
        """Persist or update the structured TaskPlan JSON and checkpoint step."""
        now = utc_now_iso()
        serialized = plan.model_dump_json()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO task_plans (task_id, plan_json, checkpoint_step, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    plan_json = excluded.plan_json,
                    checkpoint_step = excluded.checkpoint_step,
                    updated_at = excluded.updated_at
                """,
                (plan.task_id, serialized, int(checkpoint_step), now),
            )
            conn.commit()

    def get_plan(self, task_id: str) -> tuple[TaskPlan, int] | None:
        """Load persisted (TaskPlan, checkpoint_step) for `task_id`, if any."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT plan_json, checkpoint_step FROM task_plans WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            plan = TaskPlan.model_validate_json(row["plan_json"])
            return plan, int(row["checkpoint_step"])

    def save_task_memory(self, record: TaskMemoryRecord) -> TaskMemoryRecord:
        """Persist a task memory entry (separate from permanent user_memories)."""
        now = record.created_at or utc_now_iso()
        refs_json = json.dumps(list(record.file_refs))
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_memory (
                    task_id, request, objective, status, result_summary,
                    file_refs_json, user_corrections, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.task_id,
                    record.request,
                    record.objective,
                    record.status,
                    record.result_summary,
                    refs_json,
                    record.user_corrections,
                    now,
                ),
            )
            conn.commit()
            return TaskMemoryRecord(
                id=int(cur.lastrowid),
                task_id=record.task_id,
                request=record.request,
                objective=record.objective,
                status=record.status,
                result_summary=record.result_summary,
                file_refs=list(record.file_refs),
                user_corrections=record.user_corrections,
                created_at=now,
            )

    def list_task_memories(self, limit: int = 20) -> list[TaskMemoryRecord]:
        """Return recent task memory records ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM task_memory ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            out: list[TaskMemoryRecord] = []
            for r in rows:
                try:
                    refs = json.loads(r["file_refs_json"] or "[]")
                    if not isinstance(refs, list):
                        refs = []
                except json.JSONDecodeError:
                    refs = []
                out.append(
                    TaskMemoryRecord(
                        id=int(r["id"]),
                        task_id=r["task_id"],
                        request=r["request"],
                        objective=r["objective"],
                        status=r["status"],
                        result_summary=r["result_summary"],
                        file_refs=[str(x) for x in refs],
                        user_corrections=r["user_corrections"] or "",
                        created_at=r["created_at"],
                    )
                )
            return out

    def recover_interrupted_tasks(self) -> int:
        """Mark tasks left active from a prior session as INTERRUPTED."""
        in_flight = (
            TaskStatus.ANALYZING,
            TaskStatus.PLANNING,
            TaskStatus.RUNNING,
            TaskStatus.VERIFYING,
            TaskStatus.RECOVERING,
            TaskStatus.WAITING_FOR_APPROVAL,
            TaskStatus.WAITING_FOR_USER_INPUT,
        )
        placeholders = ",".join("?" for _ in in_flight)
        now = utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT id FROM tasks WHERE status IN ({placeholders})",
                in_flight,
            ).fetchall()
            for r in rows:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = ?, current_activity = ?, completed_at = ?
                    WHERE id = ?
                    """,
                    (
                        TaskStatus.INTERRUPTED,
                        "Interrupted by application restart",
                        now,
                        r["id"],
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO task_events (task_id, event_type, status, message, created_at)
                    VALUES (?, 'WARNING', ?, ?, ?)
                    """,
                    (
                        r["id"],
                        TaskStatus.INTERRUPTED,
                        "Application restarted while task was active; marked INTERRUPTED.",
                        now,
                    ),
                )
            conn.commit()
            return len(rows)
