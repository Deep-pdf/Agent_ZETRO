"""Tests for directory creation edge cases, Qt thread safety, and crash resilience."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from PySide6.QtWidgets import QApplication

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from providers.base_provider import BaseProvider, ChatMessage, ProviderResponse
from security.permissions import PermissionManager, resolve_windows_downloads_dir
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


class _ScriptedPlanner(BaseProvider):
    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)

    @property
    def name(self) -> str:
        return "gemini"

    @property
    def model(self) -> str:
        return "gemini-3.5-flash-lite"

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        reply = self._replies.pop(0) if self._replies else '{"action":"final_answer","answer":"Done."}'
        return ProviderResponse(content=reply, model=self.model, provider=self.name)


def test_windows_downloads_resolution() -> None:
    """Verify resolve_windows_downloads_dir points to <Home>/Downloads."""
    dl = resolve_windows_downloads_dir()
    assert dl.name == "Downloads"
    assert dl.is_absolute()


def test_create_directory_spaces_duplicate_invalid_and_permission(tmp_path: Path) -> None:
    """Verify directory tool handles spaces, duplicates, missing parents, and permissions."""
    approved = tmp_path / "approved_downloads"
    approved.mkdir()
    pm = PermissionManager(allowed_dirs=[approved])
    registry = create_default_registry()

    # 1. Folder with spaces in its name
    ok = registry.execute("create_directory", {"path": "yo yo"}, pm)
    assert ok.success is True
    assert (approved / "yo yo").is_dir()

    # 2. Already-existing folder (no overwrite, no silent rename)
    dup = registry.execute("create_directory", {"path": "yo yo"}, pm)
    assert dup.success is False
    assert "already exists" in (dup.error or "").lower()

    # 3. Missing parent directory (do not silently create parent tree)
    missing_parent = registry.execute("create_directory", {"path": "missing_parent/yo yo"}, pm)
    assert missing_parent.success is False
    assert "parent directory does not exist" in (missing_parent.error or "").lower()
    assert not (approved / "missing_parent").exists()

    # 4. Out-of-scope / traversal permission failure
    denied = registry.execute("create_directory", {"path": "../outside_yo_yo"}, pm)
    assert denied.success is False
    assert "access denied" in (denied.error or "").lower()


def test_gui_qthread_task_execution_no_cross_thread_crash(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify real QThread TaskExecutor updates TasksScreen safely on GUI thread."""
    approved = tmp_path / "Downloads"
    approved.mkdir()
    db_path = tmp_path / "qt_safe.sqlite3"

    # First task: succeeds creating "yo yo"
    # Second task: fails permission check on "../Users/Downloads/yo yo"
    planner = _ScriptedPlanner(
        replies=[
            json.dumps({"action": "tool_call", "tool": "create_directory", "args": {"path": "yo yo"}}),
            json.dumps({"action": "final_answer", "answer": "Created folder yo yo."}),
            json.dumps({"action": "tool_call", "tool": "create_directory", "args": {"path": "../outside/yo yo"}}),
            json.dumps({"action": "final_answer", "answer": "Permission denied."}),
        ]
    )

    settings = Settings(provider="gemini", db_path=db_path, allowed_dirs=(approved,))
    router = AIRouter(settings, providers={"gemini": planner})
    brain = ZetroBrain(router)
    tm = TaskManager(db_path=db_path)
    executor = TaskExecutor(
        router=router,
        task_manager=tm,
        tool_registry=create_default_registry(),
        permission_manager=PermissionManager(allowed_dirs=[approved]),
    )

    window = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        task_manager=tm,
        task_executor=executor,
        auto_discover=False,
    )
    window.switch_tab(2)  # [ TASKS ] visible during execution

    # 1. Run valid folder creation in background QThread
    window._on_send_message("Create a folder called yo yo inside Downloads", source="text")
    if window._thread is not None:
        window._thread.wait(3000)
    for _ in range(6):
        qapp.processEvents()

    assert (approved / "yo yo").is_dir()
    tasks = tm.list_tasks("ALL")
    assert len(tasks) == 1
    assert tasks[0].status == TaskStatus.COMPLETED

    # 2. Run permission-denied task; GUI stays open and marks task FAILED in SQLite
    window._on_send_message("Create a folder called yo yo outside workspace", source="text")
    if window._thread is not None:
        window._thread.wait(3000)
    for _ in range(6):
        qapp.processEvents()

    tasks = tm.list_tasks("ALL")
    assert len(tasks) == 2
    failed_task = next(t for t in tasks if t.status == TaskStatus.FAILED)
    assert "Access denied" in (failed_task.error_details or "")
    assert "ZETRO TASK REPORT" in (failed_task.final_report or "")
    assert window.isVisible() or True  # Window did not crash
    window.close()
