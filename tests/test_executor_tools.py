"""Tests for ZETRO's PermissionManager, ToolRegistry, built-in tools, and TaskExecutor."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Sequence

import pytest

from config.settings import Settings
from core.router import AIRouter
from memory.manager import MemoryManager
from providers.base_provider import BaseProvider, ChatMessage, ProviderError, ProviderResponse
from security.permissions import PermissionErrorDetail, PermissionManager
from tasks.executor import ApprovalCoordinator, TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry
from tools.registry import ToolRegistry


class _ScriptedProvider(BaseProvider):
    """Deterministic stub provider returning scripted JSON or raising ProviderError."""

    def __init__(self, name: str, model: str, replies: Sequence[str] = (), fail: bool = False) -> None:
        self._name = name
        self._model = model
        self._replies = list(replies)
        self._fail = fail
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        self.calls.append(list(messages))
        if self._fail:
            raise ProviderError(f"{self._name} unavailable")
        reply = self._replies.pop(0) if self._replies else '{"action":"final_answer","answer":"Done."}'
        return ProviderResponse(content=reply, model=self._model, provider=self._name)


def test_permission_manager_blocks_traversal_outside_and_secrets(tmp_path: Path) -> None:
    """Verify PermissionManager blocks path traversal, outside paths, and .env files."""
    approved = tmp_path / "workspace"
    approved.mkdir()
    pm = PermissionManager(allowed_dirs=[approved])

    # Valid path inside workspace
    ok_path = pm.validate_path("notes.txt")
    assert ok_path == (approved / "notes.txt").resolve()

    # Traversal outside workspace
    with pytest.raises(PermissionErrorDetail, match="outside approved directories"):
        pm.validate_path("../secret.txt")

    # Protected .env file
    with pytest.raises(PermissionErrorDetail, match="protected configuration file"):
        pm.validate_path(".env")


def test_tool_registry_validation_and_all_seven_builtin_tools(tmp_path: Path) -> None:
    """Verify schema validation and execution of all 7 safe Phase 8 tools."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    pm = PermissionManager(allowed_dirs=[workspace])
    registry = create_default_registry()

    assert len(registry.list_specs()) >= 7

    # Validation errors
    bad_type = registry.execute("read_file", {"path": 123}, pm)
    assert bad_type.success is False
    assert "must be str" in (bad_type.error or "")

    unknown_arg = registry.execute("get_datetime", {"extra": 1}, pm)
    assert unknown_arg.success is False

    # 1. create_directory
    r_dir = registry.execute("create_directory", {"path": "sub"}, pm)
    assert r_dir.success is True
    assert (workspace / "sub").is_dir()

    # 2. create_text_file
    r_file = registry.execute(
        "create_text_file",
        {"path": "sub/hello.txt", "content": "Hello ZETRO"},
        pm,
    )
    assert r_file.success is True
    assert (workspace / "sub" / "hello.txt").read_text(encoding="utf-8") == "Hello ZETRO"

    # Overwrite=False refuses to overwrite existing file
    r_no_over = registry.execute(
        "create_text_file",
        {"path": "sub/hello.txt", "content": "New", "overwrite": False},
        pm,
    )
    assert r_no_over.success is False

    # 3. list_directory
    r_list = registry.execute("list_directory", {"path": "sub"}, pm)
    assert r_list.success is True
    assert r_list.output["entries"][0]["name"] == "hello.txt"

    # 4. search_files
    r_search = registry.execute("search_files", {"pattern": "*.txt", "directory": "."}, pm)
    assert r_search.success is True
    assert len(r_search.output["matches"]) == 1

    # 5. read_file
    r_read = registry.execute("read_file", {"path": "sub/hello.txt"}, pm)
    assert r_read.success is True
    assert r_read.output["content"] == "Hello ZETRO"

    # 6. get_system_info
    r_sys = registry.execute("get_system_info", {}, pm)
    assert r_sys.success is True
    assert "python" in r_sys.output

    # 7. get_datetime
    r_dt = registry.execute("get_datetime", {}, pm)
    assert r_dt.success is True
    assert "utc_iso" in r_dt.output


def test_task_executor_multi_step_tool_planning_and_report(tmp_path: Path) -> None:
    """Verify TaskExecutor plans, executes tools, persists events, and builds factual report."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("ZETRO status: nominal", encoding="utf-8")
    db_path = tmp_path / "exec.sqlite3"

    planner = _ScriptedProvider(
        "gemini",
        "gemini-3.5-flash-lite",
        replies=[
            json.dumps({"action": "tool_call", "tool": "read_file", "args": {"path": "notes.txt"}}),
            json.dumps({"action": "final_answer", "answer": "The file says ZETRO status is nominal."}),
        ],
    )
    settings = Settings(provider="gemini", db_path=db_path, allowed_dirs=(workspace,))
    router = AIRouter(settings, providers={"gemini": planner})
    tm = TaskManager(db_path=db_path)
    mem = MemoryManager(db_path=db_path)
    executor = TaskExecutor(
        router=router,
        task_manager=tm,
        tool_registry=create_default_registry(),
        permission_manager=PermissionManager(allowed_dirs=[workspace]),
        memory_manager=mem,
    )

    rec, _ = tm.create_task("Read notes.txt and summarize it", source="text")
    outcome = executor.execute(rec.id, rec.original_request)

    assert outcome.status == TaskStatus.COMPLETED
    assert outcome.response is not None
    assert "nominal" in outcome.response.content

    saved = tm.get_task(rec.id)
    assert saved is not None
    assert saved.status == TaskStatus.COMPLETED
    assert "Executed read_file" in (saved.final_report or "")
    assert len(mem.get_recent_history()) == 2


def test_task_executor_requires_approval_for_overwrite_and_handles_denial(tmp_path: Path) -> None:
    """Verify overwrite triggers WAITING FOR APPROVAL and denial cancels safely."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    target = workspace / "data.txt"
    target.write_text("original", encoding="utf-8")
    db_path = tmp_path / "approval.sqlite3"

    planner = _ScriptedProvider(
        "ollama",
        "gemma3:4b",
        replies=[
            json.dumps(
                {
                    "action": "tool_call",
                    "tool": "create_text_file",
                    "args": {"path": "data.txt", "content": "overwritten", "overwrite": True},
                }
            )
        ],
    )
    settings = Settings(provider="ollama", db_path=db_path, allowed_dirs=(workspace,))
    router = AIRouter(settings, providers={"ollama": planner})
    tm = TaskManager(db_path=db_path)
    coord = ApprovalCoordinator()
    executor = TaskExecutor(
        router=router,
        task_manager=tm,
        tool_registry=create_default_registry(),
        permission_manager=PermissionManager(allowed_dirs=[workspace], require_confirmation=True),
        approval_coordinator=coord,
    )

    rec, _ = tm.create_task("Overwrite data.txt", source="manual")

    def deny_when_requested(tid: str) -> None:
        pending = [a for a in tm.list_approvals(tid) if a.decision == "PENDING"]
        assert len(pending) == 1
        tm.resolve_approval(pending[0].id, approved=False)
        coord.resolve(pending[0].id, False)

    outcome = executor.execute(rec.id, rec.original_request, on_approval_requested=deny_when_requested)
    assert outcome.status == TaskStatus.CANCELLED
    # File was NOT overwritten
    assert target.read_text(encoding="utf-8") == "original"


def test_task_executor_provider_failure_and_cancellation(tmp_path: Path) -> None:
    """Verify provider failures mark FAILED and cancel_event marks CANCELLED."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db_path = tmp_path / "fail_cancel.sqlite3"

    failing = _ScriptedProvider("gemini", "m1", fail=True)
    settings = Settings(provider="gemini", db_path=db_path, allowed_dirs=(workspace,))
    tm = TaskManager(db_path=db_path)

    exec_fail = TaskExecutor(
        router=AIRouter(settings, providers={"gemini": failing}),
        task_manager=tm,
        tool_registry=ToolRegistry(),
        permission_manager=PermissionManager(allowed_dirs=[workspace]),
    )
    r1, _ = tm.create_task("Check system info", source="text")
    out1 = exec_fail.execute(r1.id, r1.original_request)
    assert out1.status == TaskStatus.FAILED
    assert "unavailable" in (out1.error or "")

    r2, _ = tm.create_task("List directory", source="voice_ptt")
    cancel_evt = threading.Event()
    cancel_evt.set()
    out2 = exec_fail.execute(r2.id, r2.original_request, cancel_event=cancel_evt)
    assert out2.status == TaskStatus.CANCELLED
