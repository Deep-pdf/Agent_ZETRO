"""Comprehensive tests for ZETRO's persistent Task Control Center."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Sequence

from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QMessageBox

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from interface.worker import ChatWorker
from providers.base_provider import BaseProvider, ChatMessage, ProviderError, ProviderResponse
from tasks.manager import TaskManager, is_actionable_task
from tasks.models import TaskStatus
from tasks.repository import SQLiteTaskRepository


class _StubProvider(BaseProvider):
    def __init__(self, name: str, model: str, reply: str = "Task done", fail: bool = False) -> None:
        self._name = name
        self._model = model
        self._reply = reply
        self._fail = fail

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        if self._fail:
            raise ProviderError("Simulated provider failure")
        return ProviderResponse(content=self._reply, model=self._model, provider=self._name)


def test_actionable_task_detection_excludes_casual_chat() -> None:
    """Verify greetings are excluded while actionable requests qualify as tasks."""
    assert is_actionable_task("hi") is False
    assert is_actionable_task("Hello!") is False
    assert is_actionable_task("thank you") is False
    assert is_actionable_task("how are you?") is False

    assert is_actionable_task("Analyze the Python error logs") is True
    assert is_actionable_task("Write a script to organize downloads") is True
    assert is_actionable_task("Explain how SQLite handles concurrent transactions") is True


def test_task_lifecycle_transitions_events_reports_and_persistence(tmp_path: Path) -> None:
    """Verify SQLite persistence, status transitions, timeline events, and reports."""
    db_path = tmp_path / "tasks_persist.sqlite3"
    tm1 = TaskManager(db_path=db_path)

    rec, created = tm1.create_task("Summarize Python best practices", source="text", provider="gemini", model="m1")
    assert created is True
    assert rec.status == TaskStatus.QUEUED
    assert rec.progress_percent is None  # Indeterminate when unknown

    # Duplicate active task prevention
    dup, created_dup = tm1.create_task("summarize   python best practices", source="voice_ptt")
    assert created_dup is False
    assert dup.id == rec.id

    tm1.transition(rec.id, TaskStatus.PLANNING, activity="Planning")
    tm1.transition(rec.id, TaskStatus.RUNNING, activity="Running")
    completed = tm1.complete_task(
        rec.id,
        result_text="Use type hints and pytest.",
        provider="gemini",
        model="m1",
        actions_performed=("Analyzed query", "Generated response"),
    )
    assert completed is not None
    assert completed.status == TaskStatus.COMPLETED
    assert completed.progress_percent == 100
    assert "ZETRO TASK REPORT" in (completed.final_report or "")
    assert "Analyzed query" in (completed.final_report or "")

    # Reconnect after simulated restart
    tm2 = TaskManager(db_path=db_path)
    reloaded = tm2.get_task(rec.id)
    assert reloaded is not None
    assert reloaded.status == TaskStatus.COMPLETED
    assert len(tm2.list_events(rec.id)) >= 4

    # Clear completed from active view preserves history in ARCHIVED
    hidden_count = tm2.clear_completed_from_active()
    assert hidden_count == 1
    assert tm2.list_tasks("ALL") == []
    assert len(tm2.list_tasks("ARCHIVED")) == 1


def test_interrupted_tasks_recovered_honestly_on_restart(tmp_path: Path) -> None:
    """Verify tasks left RUNNING at crash/restart are marked INTERRUPTED."""
    db_path = tmp_path / "interrupted.sqlite3"
    repo = SQLiteTaskRepository(db_path=db_path)
    rec = repo.create_task("Build report", "Build report", "Build report", "text", "gemini", "m1")
    repo.update_task_status(rec.id, TaskStatus.RUNNING, activity="Executing")

    # Restarting TaskManager marks it INTERRUPTED instead of auto-restarting
    tm = TaskManager(db_path=db_path)
    recovered = tm.get_task(rec.id)
    assert recovered is not None
    assert recovered.status == TaskStatus.INTERRUPTED


def test_permission_approval_workflow(tmp_path: Path) -> None:
    """Verify approval requests transition task to WAITING FOR APPROVAL and resolve cleanly."""
    tm = TaskManager(db_path=tmp_path / "approvals.sqlite3")
    rec, _ = tm.create_task("Clean temporary folder", source="manual")
    approval = tm.request_approval(rec.id, "delete_temp", "C:/temp/old.tmp")

    waiting = tm.get_task(rec.id)
    assert waiting is not None
    assert waiting.status == TaskStatus.WAITING_FOR_APPROVAL

    resolved = tm.resolve_approval(approval.id, approved=True)
    assert resolved is not None
    assert resolved.decision == "APPROVED"


def test_worker_handles_completion_failure_and_cancellation(tmp_path: Path) -> None:
    """Verify ChatWorker emits task_updated, generates failure report, and honors cancel."""
    tm = TaskManager(db_path=tmp_path / "worker_tasks.sqlite3")
    settings = Settings(provider="gemini", db_path=tmp_path / "worker_tasks.sqlite3")

    # 1. Failure report
    fail_brain = ZetroBrain(AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1", fail=True)}))
    t_fail, _ = tm.create_task("Analyze logs", source="text")
    fail_worker = ChatWorker(fail_brain, "Analyze logs", task_manager=tm, task_id=t_fail.id)
    errors: list[str] = []
    fail_worker.error.connect(errors.append)
    fail_worker.run()
    assert errors == ["Simulated provider failure"]
    failed_rec = tm.get_task(t_fail.id)
    assert failed_rec is not None
    assert failed_rec.status == TaskStatus.FAILED
    assert "Simulated provider failure" in (failed_rec.final_report or "")

    # 2. Cooperative cancellation
    ok_brain = ZetroBrain(AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1")}))
    t_cancel, _ = tm.create_task("Summarize docs", source="voice_listen")
    cancel_evt = threading.Event()
    cancel_evt.set()
    cancel_worker = ChatWorker(
        ok_brain,
        "Summarize docs",
        task_manager=tm,
        task_id=t_cancel.id,
        cancel_event=cancel_evt,
    )
    cancelled_ids: list[str] = []
    cancel_worker.cancelled.connect(cancelled_ids.append)
    cancel_worker.run()
    assert cancelled_ids == [t_cancel.id]
    cancelled_rec = tm.get_task(t_cancel.id)
    assert cancelled_rec is not None
    assert cancelled_rec.status == TaskStatus.CANCELLED


def test_gui_tasks_tab_creation_from_text_voice_and_exclusion(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify GUI Tasks tab tracks text/voice tasks, excludes greetings, and renders details."""
    db_path = tmp_path / "gui_tasks.sqlite3"
    settings = Settings(provider="gemini", db_path=db_path)
    brain = ZetroBrain(AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1")}))
    tm = TaskManager(db_path=db_path)

    window = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        task_manager=tm,
        auto_discover=False,
    )

    # Greeting does NOT create a task
    window._on_send_message("hello", source="text")
    if window._thread is not None:
        window._thread.wait(3000)
    for _ in range(4):
        qapp.processEvents()
    assert window._thread is None
    assert tm.get_overview_counts()["total"] == 0

    # Actionable request from voice_ptt creates a task and completes
    window._on_send_message("Compare Python and Rust performance", source="voice_ptt")
    if window._thread is not None:
        window._thread.wait(3000)
    for _ in range(4):
        qapp.processEvents()

    counts = tm.get_overview_counts()
    assert counts["total"] == 1
    assert counts["completed"] == 1

    window.switch_tab(2)  # [ TASKS ]
    assert window.tasks_screen.task_list.count() == 1
    assert "COMPLETED" in window.tasks_screen.detail_meta.text()
    assert "ZETRO TASK REPORT" in window.tasks_screen.report_view.toPlainText()
    window.close()


def test_gui_delete_any_task_and_clear_history_button(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify [ DELETE ] removes any task regardless of status and [ CLEAR HISTORY ] clears all."""
    db_path = tmp_path / "delete_tasks.sqlite3"
    settings = Settings(provider="gemini", db_path=db_path)
    brain = ZetroBrain(AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1")}))
    tm = TaskManager(db_path=db_path)

    t1, _ = tm.create_task("Analyze logs", source="text")
    t2, _ = tm.create_task("Read notes", source="text")
    tm.complete_task(t2.id, "Done", "gemini", "m1")

    window = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        task_manager=tm,
        auto_discover=False,
    )
    window.switch_tab(2)  # [ TASKS ]
    assert hasattr(window.tasks_screen, "clear_history_button")
    assert window.tasks_screen.clear_history_button.text() == "[ CLEAR HISTORY ]"
    assert window.tasks_screen.task_list.count() == 2

    # Delete queued/non-completed task t1
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        window.tasks_screen._selected_task_id = t1.id
        window.tasks_screen.delete_button.click()
    assert tm.get_task(t1.id) is None
    assert window.tasks_screen.task_list.count() == 1

    # Clear history removes remaining completed task t2
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        window.tasks_screen.clear_history_button.click()
    assert tm.get_overview_counts()["total"] == 0
    assert window.tasks_screen.task_list.count() == 0
    window.close()
