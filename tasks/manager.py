"""Task lifecycle manager, actionable detection, and report generation."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Sequence

from tasks.models import (
    StepStatus,
    TaskApproval,
    TaskEvent,
    TaskMemoryRecord,
    TaskPlan,
    TaskRecord,
    TaskStatus,
)
from tasks.repository import SQLiteTaskRepository, utc_now_iso

_CASUAL_PHRASES: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "yo",
        "sup",
        "thanks",
        "thank you",
        "ok",
        "okay",
        "cool",
        "nice",
        "bye",
        "goodbye",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "how are you",
        "what is your name",
        "who are you",
    }
)

_ACTION_STARTERS: tuple[str, ...] = (
    "create",
    "write",
    "build",
    "make",
    "generate",
    "analyze",
    "analyse",
    "summarize",
    "explain",
    "compare",
    "debug",
    "fix",
    "check",
    "list",
    "plan",
    "review",
    "search",
    "find",
    "calculate",
    "convert",
    "design",
    "implement",
    "audit",
    "test",
    "run",
    "open",
    "move",
    "copy",
    "rename",
    "organize",
    "organise",
    "delete",
    "remove",
    "edit",
    "read",
    "save",
    "append",
    "overwrite",
    "help me",
)


def is_actionable_task(text: str) -> bool:
    """Return True if `text` is an actionable task rather than casual chat."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return False
    lowered = re.sub(r"[!?.]+$", "", cleaned.lower()).strip()
    if lowered in _CASUAL_PHRASES:
        return False

    for starter in _ACTION_STARTERS:
        if lowered == starter or lowered.startswith(f"{starter} "):
            return True

    # Longer substantive requests (> 5 words) are treated as actionable tasks
    return len(cleaned.split()) >= 6


def _make_title(request: str) -> str:
    cleaned = re.sub(r"\s+", " ", request.strip())
    return cleaned if len(cleaned) <= 52 else cleaned[:49] + "..."


def build_final_report(
    task: TaskRecord,
    actions_performed: Sequence[str] = (),
    files_changed: Sequence[str] = (),
    warnings: Sequence[str] = (),
    plan: TaskPlan | None = None,
    verification_notes: Sequence[str] = (),
    attention_items: Sequence[str] = (),
) -> str:
    """Build a structured, factual report for a finished/failed/cancelled task."""
    actions_block = (
        "\n".join(f"- {a}" for a in actions_performed)
        if actions_performed
        else "- None recorded"
    )
    files_block = (
        "\n".join(f"- {f}" for f in files_changed)
        if files_changed
        else "- None"
    )
    warnings_block = (
        "\n".join(f"- {w}" for w in warnings)
        if warnings
        else "- None"
    )
    result_preview = task.final_result or "None"
    error_preview = task.error_details or "None"

    results_lines: list[str] = []
    ver_lines: list[str] = []
    if plan is not None:
        succeeded = [s for s in plan.steps if s.status == StepStatus.COMPLETED]
        failed = [s for s in plan.steps if s.status == StepStatus.FAILED]
        skipped = [s for s in plan.steps if s.status in (StepStatus.SKIPPED, StepStatus.CANCELLED)]
        results_lines.append(
            f"- Successful steps: {len(succeeded)}/{len(plan.steps)} | "
            f"Failed: {len(failed)} | Skipped/Cancelled: {len(skipped)}"
        )
        for s in plan.steps:
            detail = s.result_summary or s.error or s.status
            results_lines.append(f"- Step {s.step_id} ({s.title}): [{s.status}] {detail}")
        verified_ok = sum(1 for s in plan.steps if s.verification_status == "PASSED")
        ver_lines.append(f"- Verified steps: {verified_ok}/{len(plan.steps)}")
        ver_lines.append(f"- Failed operations: {len(failed)}")
    else:
        results_lines.append(result_preview)
        ver_lines.append(f"- Failed operations: {1 if task.status == TaskStatus.FAILED else 0}")

    for note in verification_notes:
        ver_lines.append(f"- {note}")

    if attention_items:
        attn_block = "\n".join(f"- {a}" for a in attention_items)
    else:
        attn_block = "- None"

    results_block = "\n".join(results_lines)
    ver_block = "\n".join(ver_lines)

    return (
        f"ZETRO TASK REPORT // {task.id}\n"
        f"========================================\n"
        f"TITLE            : {task.title}\n"
        f"TASK             : {plan.objective if plan else task.title}\n"
        f"STATUS           : {task.status}\n"
        f"SOURCE           : {task.source.upper()}\n"
        f"AI PROVIDER      : {task.provider or 'N/A'} ({task.model or 'N/A'})\n"
        f"CREATED AT       : {task.created_at}\n"
        f"COMPLETED AT     : {task.completed_at or 'N/A'}\n"
        f"----------------------------------------\n"
        f"ORIGINAL REQUEST:\n{task.original_request}\n\n"
        f"RESULTS:\n{results_block}\n\n"
        f"SUMMARY:\n{result_preview}\n\n"
        f"ACTIONS PERFORMED:\n{actions_block}\n\n"
        f"FILES CREATED/MODIFIED:\n{files_block}\n\n"
        f"VERIFICATION:\n{ver_block}\n\n"
        f"REQUIRING ATTENTION:\n{attn_block}\n\n"
        f"WARNINGS:\n{warnings_block}\n\n"
        f"ERRORS:\n{error_preview}\n"
    )


class TaskManager:
    """High-level coordinator for persistent tasks, events, and reports."""

    def __init__(self, db_path: Path) -> None:
        self._repo = SQLiteTaskRepository(db_path=db_path)
        self._repo.recover_interrupted_tasks()

    @property
    def db_path(self) -> Path:
        return self._repo.db_path

    def create_task(
        self,
        request: str,
        source: str = "text",
        title: str | None = None,
        description: str | None = None,
        provider: str = "",
        model: str = "",
        prevent_duplicate: bool = True,
    ) -> tuple[TaskRecord, bool]:
        """Create a persistent task record, preventing active duplicates."""
        cleaned = request.strip()
        if not cleaned:
            raise ValueError("Task request cannot be empty.")

        if prevent_duplicate:
            dup = self._repo.find_active_duplicate(cleaned)
            if dup is not None:
                return dup, False

        record = self._repo.create_task(
            title=title.strip() if title and title.strip() else _make_title(cleaned),
            original_request=cleaned,
            description=description.strip() if description and description.strip() else cleaned,
            source=source,
            provider=provider,
            model=model,
        )
        return record, True

    def get_task(self, task_id: str) -> TaskRecord | None:
        return self._repo.get_task(task_id)

    def list_tasks(self, status_filter: str = "ALL") -> list[TaskRecord]:
        if status_filter == "ARCHIVED":
            return [t for t in self._repo.list_tasks(include_hidden=True) if t.hidden_from_active]

        tasks = self._repo.list_tasks(include_hidden=False)
        if status_filter == "ALL":
            return tasks
        if status_filter == "ACTIVE":
            return [t for t in tasks if t.status in TaskStatus.ACTIVE_SET]
        return [t for t in tasks if t.status == status_filter]

    def get_overview_counts(self) -> dict[str, int]:
        all_tasks = self._repo.list_tasks(include_hidden=True)
        return {
            "total": len(all_tasks),
            "active": sum(1 for t in all_tasks if t.status in TaskStatus.ACTIVE_SET),
            "queued": sum(1 for t in all_tasks if t.status == TaskStatus.QUEUED),
            "completed": sum(1 for t in all_tasks if t.status == TaskStatus.COMPLETED),
            "failed": sum(1 for t in all_tasks if t.status == TaskStatus.FAILED),
        }

    def list_events(self, task_id: str) -> list[TaskEvent]:
        return self._repo.list_events(task_id)

    def list_approvals(self, task_id: str) -> list[TaskApproval]:
        return self._repo.list_approvals(task_id)

    def transition(
        self,
        task_id: str,
        status: str,
        activity: str = "",
        progress_percent: int | None = None,
        provider: str | None = None,
        model: str | None = None,
        event_message: str | None = None,
    ) -> TaskRecord | None:
        started = utc_now_iso() if status in (TaskStatus.PLANNING, TaskStatus.RUNNING) else None
        return self._repo.update_task_status(
            task_id=task_id,
            status=status,
            activity=activity,
            progress_percent=progress_percent,
            provider=provider,
            model=model,
            started_at=started,
            event_message=event_message,
        )

    def add_step_event(self, task_id: str, message: str) -> TaskEvent:
        return self._repo.add_event(task_id, "STEP", message)

    def request_approval(
        self,
        task_id: str,
        action_name: str,
        action_detail: str,
    ) -> TaskApproval:
        self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.WAITING_FOR_APPROVAL,
            activity=f"Waiting for approval: {action_name}",
            progress_percent=None,
            event_message=f"Paused for user approval: {action_name}",
        )
        return self._repo.create_approval(task_id, action_name, action_detail)

    def resolve_approval(self, approval_id: int, approved: bool) -> TaskApproval | None:
        return self._repo.resolve_approval(approval_id, approved=approved)

    def save_plan(self, plan: TaskPlan, checkpoint_step: int = 0) -> None:
        self._repo.save_plan(plan, checkpoint_step=checkpoint_step)

    def get_plan(self, task_id: str) -> tuple[TaskPlan, int] | None:
        return self._repo.get_plan(task_id)

    def save_task_memory(self, record: TaskMemoryRecord) -> TaskMemoryRecord:
        return self._repo.save_task_memory(record)

    def list_task_memories(self, limit: int = 20) -> list[TaskMemoryRecord]:
        return self._repo.list_task_memories(limit=limit)

    def complete_task(
        self,
        task_id: str,
        result_text: str,
        provider: str,
        model: str,
        actions_performed: Sequence[str] = (),
        files_changed: Sequence[str] = (),
        warnings: Sequence[str] = (),
        plan: TaskPlan | None = None,
        verification_notes: Sequence[str] = (),
        attention_items: Sequence[str] = (),
    ) -> TaskRecord | None:
        now = utc_now_iso()
        updated = self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            activity="Completed",
            progress_percent=100,
            provider=provider,
            model=model,
            completed_at=now,
            final_result=result_text,
            event_message=f"Completed via {provider} ({model})",
        )
        if updated is None:
            return None
        report = build_final_report(
            updated,
            actions_performed=actions_performed,
            files_changed=files_changed,
            warnings=warnings,
            plan=plan,
            verification_notes=verification_notes,
            attention_items=attention_items,
        )
        return self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            activity="Completed",
            progress_percent=100,
            final_report=report,
            event_type="REPORT",
            event_message="Generated final task report",
        )

    def fail_task(
        self,
        task_id: str,
        error_text: str,
        provider: str = "",
        model: str = "",
        actions_performed: Sequence[str] = (),
        plan: TaskPlan | None = None,
        warnings: Sequence[str] = (),
        verification_notes: Sequence[str] = (),
        attention_items: Sequence[str] = (),
        status: str = TaskStatus.FAILED,
    ) -> TaskRecord | None:
        now = utc_now_iso()
        target_status = (
            TaskStatus.PARTIALLY_COMPLETED
            if status == TaskStatus.PARTIALLY_COMPLETED
            else TaskStatus.FAILED
        )
        activity_label = (
            "Partially completed"
            if target_status == TaskStatus.PARTIALLY_COMPLETED
            else "Failed"
        )
        updated = self._repo.update_task_status(
            task_id=task_id,
            status=target_status,
            activity=activity_label,
            progress_percent=None,
            provider=provider or None,
            model=model or None,
            completed_at=now,
            error_details=error_text,
            event_type="ERROR",
            event_message=f"Task {activity_label.lower()}: {error_text}",
        )
        if updated is None:
            return None
        report = build_final_report(
            updated,
            actions_performed=actions_performed,
            warnings=warnings,
            plan=plan,
            verification_notes=verification_notes,
            attention_items=attention_items,
        )
        return self._repo.update_task_status(
            task_id=task_id,
            status=target_status,
            activity=activity_label,
            progress_percent=None,
            final_report=report,
            event_type="REPORT",
            event_message=f"Generated {activity_label.lower()} report",
        )

    def cancel_task(
        self,
        task_id: str,
        actions_performed: Sequence[str] = (),
    ) -> TaskRecord | None:
        now = utc_now_iso()
        updated = self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.CANCELLED,
            activity="Cancelled by user",
            progress_percent=None,
            completed_at=now,
            event_message="Task cancelled by user",
        )
        if updated is None:
            return None
        report = build_final_report(
            updated,
            actions_performed=actions_performed,
            warnings=("Task was cancelled before completion.",),
        )
        return self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.CANCELLED,
            activity="Cancelled by user",
            progress_percent=None,
            final_report=report,
            event_type="REPORT",
            event_message="Generated cancellation report",
        )

    def pause_task(self, task_id: str) -> TaskRecord | None:
        return self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.PAUSED,
            activity="Paused by user",
            progress_percent=None,
            event_message="Task paused",
        )

    def resume_task(self, task_id: str) -> TaskRecord | None:
        return self._repo.update_task_status(
            task_id=task_id,
            status=TaskStatus.QUEUED,
            activity="Resumed and queued",
            progress_percent=None,
            event_message="Task resumed",
        )

    def clear_completed_from_active(self) -> int:
        return self._repo.hide_completed_from_active()

    def delete_task(self, task_id: str) -> bool:
        """Delete a single task record and its events/approvals."""
        return self._repo.delete_task(task_id)

    def clear_all_tasks(self) -> int:
        """Delete all task history from SQLite."""
        return self._repo.clear_all_tasks()
