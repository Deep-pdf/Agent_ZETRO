"""Data models and status constants for ZETRO's Task Control Center."""

from __future__ import annotations

from dataclasses import dataclass


class TaskStatus:
    """Canonical task lifecycle statuses."""

    QUEUED = "QUEUED"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    WAITING_FOR_APPROVAL = "WAITING FOR APPROVAL"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"

    ACTIVE_SET: frozenset[str] = frozenset(
        {QUEUED, PLANNING, RUNNING, WAITING_FOR_APPROVAL, PAUSED}
    )
    TERMINAL_SET: frozenset[str] = frozenset(
        {COMPLETED, FAILED, CANCELLED, INTERRUPTED}
    )


@dataclass(frozen=True)
class TaskRecord:
    """Represents a persistent task in SQLite."""

    id: str
    title: str
    original_request: str
    description: str
    source: str
    status: str
    progress_percent: int | None
    current_activity: str
    provider: str
    model: str
    created_at: str
    started_at: str | None
    completed_at: str | None
    final_result: str | None
    error_details: str | None
    final_report: str | None
    hidden_from_active: bool = False


@dataclass(frozen=True)
class TaskEvent:
    """A timestamped execution or status-transition event for a task."""

    id: int
    task_id: str
    event_type: str
    status: str | None
    message: str
    created_at: str


@dataclass(frozen=True)
class TaskApproval:
    """Represents a pending or resolved tool/action permission request."""

    id: int
    task_id: str
    action_name: str
    action_detail: str
    decision: str  # PENDING, APPROVED, DENIED
    created_at: str
    decided_at: str | None
