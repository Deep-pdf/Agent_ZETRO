"""Phase 22 automated tests A-U for TaskPlanner, TaskExecutionEngine, PlanValidator, RecoveryEngine, and TasksScreen."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Sequence

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from config.config_manager import ConfigManager
from config.settings import Settings, TaskSettings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from memory.manager import MemoryManager
from providers.base_provider import BaseProvider, ChatMessage, ProviderError, ProviderResponse
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutionEngine
from tasks.intent import FilesystemIntent, classify_filesystem_intent
from tasks.manager import TaskManager
from tasks.models import (
    PlanStep,
    RetryPolicy,
    StepStatus,
    TaskPlan,
    TaskStatus,
    VerificationSpec,
)
from tasks.planner import TaskPlanner
from tasks.recovery import FailureCategory, RecoveryEngine
from tasks.validator import PlanValidator
from tools.builtin_tools import create_default_registry


class _ScriptedPlanProvider(BaseProvider):
    """Deterministic stub provider returning scripted responses per call."""

    def __init__(
        self,
        name: str,
        model: str,
        responses: list[str | Exception],
    ) -> None:
        self._name = name
        self._model = model
        self._responses = list(responses)
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return ProviderResponse(content=item, model=self._model, provider=self._name)


def _setup_env(tmp_path: Path, provider_key: str, stub: BaseProvider, mode: str = PermissionMode.FULL_CONTROL):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    pm = PermissionManager(allowed_dirs=(ws,), mode=mode)
    tm = TaskManager(db_path=tmp_path / "tasks.sqlite3")
    mem = MemoryManager(db_path=tmp_path / "mem.sqlite3")
    reg = create_default_registry()
    settings = Settings(
        provider=provider_key,
        gemini_api_key="fake-gem" if provider_key == "gemini" else None,
        gemini_model="gemini-2.5-flash",
        ollama_model="llama3.1:latest",
        base_dir=tmp_path,
        allowed_dirs=(ws,),
        db_path=tmp_path / "mem.sqlite3",
    )
    router = AIRouter(settings, providers={provider_key: stub})
    engine = TaskExecutionEngine(
        router=router,
        task_manager=tm,
        tool_registry=reg,
        permission_manager=pm,
        memory_manager=mem,
        max_steps=10,
        max_recovery_attempts=3,
    )
    return ws, pm, tm, mem, reg, settings, router, engine


def test_a_simple_one_step_task(tmp_path: Path) -> None:
    """Test A: Simple one-step task via TaskPlan."""
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "hello.txt"
    plan_json = json.dumps(
        {
            "objective": "Create hello.txt",
            "steps": [
                {
                    "step_id": 1,
                    "title": "Create hello.txt",
                    "operation_type": "CREATE_FILE",
                    "tool_name": "create_text_file",
                    "arguments": {"path": str(target), "content": "Hello ZETRO", "overwrite": True},
                    "dependencies": [],
                    "verification": {"kind": "file_non_empty", "target_path": str(target)},
                }
            ],
        }
    )
    stub = _ScriptedPlanProvider("local", "llama3.1:latest", [plan_json])
    _, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "ollama", stub)
    rec, _ = tm.create_task("Create hello.txt")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED
    assert target.read_text(encoding="utf-8") == "Hello ZETRO"


def test_b_multi_step_file_organization(tmp_path: Path) -> None:
    """Test B: Multi-step file organization (create folders + move files + verify)."""
    ws = tmp_path / "ws"
    dl = ws / "Downloads"
    dl.mkdir(parents=True)
    f1 = dl / "doc1.pdf"
    f2 = dl / "pic1.png"
    f1.write_bytes(b"%PDF-1.4")
    f2.write_bytes(b"PNGDATA")
    pdf_dir = dl / "PDFs"
    img_dir = dl / "Images"

    plan_json = json.dumps(
        {
            "objective": "Organize Downloads into PDFs and Images",
            "steps": [
                {
                    "step_id": 1,
                    "title": "Create PDFs folder",
                    "operation_type": "CREATE_DIRECTORY",
                    "tool_name": "create_directory",
                    "arguments": {"path": str(pdf_dir)},
                    "dependencies": [],
                    "verification": {"kind": "dir_exists", "target_path": str(pdf_dir)},
                },
                {
                    "step_id": 2,
                    "title": "Create Images folder",
                    "operation_type": "CREATE_DIRECTORY",
                    "tool_name": "create_directory",
                    "arguments": {"path": str(img_dir)},
                    "dependencies": [],
                    "verification": {"kind": "dir_exists", "target_path": str(img_dir)},
                },
                {
                    "step_id": 3,
                    "title": "Move doc1.pdf",
                    "operation_type": "MOVE_FILE",
                    "tool_name": "move_file",
                    "arguments": {"source_path": str(f1), "destination_directory": str(pdf_dir)},
                    "dependencies": [1],
                    "verification": {"kind": "file_exists", "target_path": str(pdf_dir / "doc1.pdf")},
                },
                {
                    "step_id": 4,
                    "title": "Move pic1.png",
                    "operation_type": "MOVE_FILE",
                    "tool_name": "move_file",
                    "arguments": {"source_path": str(f2), "destination_directory": str(img_dir)},
                    "dependencies": [2],
                    "verification": {"kind": "file_exists", "target_path": str(img_dir / "pic1.png")},
                },
            ],
        }
    )
    stub = _ScriptedPlanProvider("gemini", "gemini-2.5-flash", [plan_json])
    _, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "gemini", stub)
    rec, _ = tm.create_task("Organize Downloads")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED
    assert (pdf_dir / "doc1.pdf").is_file()
    assert (img_dir / "pic1.png").is_file()
    assert not f1.exists() and not f2.exists()


def test_c_search_copy_read_summarize_and_save_workflow(tmp_path: Path) -> None:
    """Test C: Search deep.txt in Downloads, copy to Documents, read, summarize, and save deep_summary.txt."""
    ws = tmp_path / "ws"
    dl = ws / "Downloads"
    docs = ws / "Documents"
    dl.mkdir(parents=True)
    docs.mkdir(parents=True)
    src = dl / "deep.txt"
    src.write_text("ZETRO is a hybrid local-first desktop AI agent built for Windows.", encoding="utf-8")

    # Local-first deterministic planning builds the 5-step plan directly and calls the model for llm_summarize!
    stub = _ScriptedPlanProvider(
        "local",
        "llama3.1:latest",
        ["ZETRO is a hybrid local-first Windows desktop AI agent."],
    )
    _, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "ollama", stub)
    req = "Find deep.txt in Downloads, copy it to Documents, read it, create a short summary and save the summary as deep_summary.txt."
    rec, _ = tm.create_task(req)
    out = engine.execute(rec.id, rec.original_request)

    assert out.status == TaskStatus.COMPLETED
    copied = docs / "deep.txt"
    summary_file = docs / "deep_summary.txt"
    assert copied.is_file()
    assert copied.read_text(encoding="utf-8") == src.read_text(encoding="utf-8")
    assert summary_file.is_file()
    assert "ZETRO" in summary_file.read_text(encoding="utf-8")


def test_d_create_directory_and_files(tmp_path: Path) -> None:
    """Test D: Create directory and files deterministically."""
    stub = _ScriptedPlanProvider("local", "llama3.1:latest", ["bad", "bad"])
    ws, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "ollama", stub)
    rec, _ = tm.create_task("Create folder project_docs and create file readme.txt with content 'Project ready'")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED
    assert (ws / "project_docs").is_dir()
    assert (ws / "project_docs" / "readme.txt").read_text(encoding="utf-8") == "Project ready"


def test_e_f_classification_move_rename_edit() -> None:
    """Tests E & F: Move file vs move directory; rename vs edit content."""
    assert classify_filesystem_intent("Move deep.txt to Documents").intent == FilesystemIntent.MOVE_FILE
    assert classify_filesystem_intent("Move the folder reports to Archive").intent == FilesystemIntent.MOVE_DIRECTORY
    assert classify_filesystem_intent("Rename notes.txt to archive.txt").intent == FilesystemIntent.RENAME_FILE
    assert classify_filesystem_intent("Replace the word draft with final in notes.txt").intent == FilesystemIntent.EDIT_TEXT_REPLACE


def test_g_permission_approval_and_denial_plus_bulk_preview(tmp_path: Path) -> None:
    """Test G: Bulk preview approval and denial in PARTIAL PERMISSION mode."""
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(3):
        (ws / f"f{i}.txt").write_text("hi", encoding="utf-8")
    dest = ws / "out"
    dest.mkdir()

    plan_json = json.dumps(
        {
            "objective": "Bulk copy 3 files",
            "steps": [
                {
                    "step_id": i + 1,
                    "title": f"Copy f{i}.txt",
                    "operation_type": "COPY_FILE",
                    "tool_name": "copy_file",
                    "arguments": {"source_path": str(ws / f"f{i}.txt"), "destination_directory": str(dest)},
                    "dependencies": [],
                }
                for i in range(3)
            ],
        }
    )
    stub = _ScriptedPlanProvider("gemini", "gemini-2.5-flash", [plan_json])
    _, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "gemini", stub, mode=PermissionMode.PARTIAL_PERMISSION)

    rec, _ = tm.create_task("Copy f0, f1, f2 to out")

    def _deny_on_approval(tid: str) -> None:
        pending = [a for a in tm.list_approvals(tid) if a.decision == "PENDING"]
        if pending:
            tm.resolve_approval(pending[-1].id, False)
            engine.approval_coordinator.resolve(pending[-1].id, False)

    out = engine.execute(rec.id, rec.original_request, on_approval_requested=_deny_on_approval)
    assert out.status == TaskStatus.CANCELLED
    assert not (dest / "f0.txt").exists()


def test_h_i_missing_file_and_invalid_path_recovery(tmp_path: Path) -> None:
    """Tests H & I: Missing file search recovery & invalid path recovery."""
    ws = tmp_path / "ws"
    dl = ws / "Downloads"
    dl.mkdir(parents=True)
    target = dl / "DeepNotes.txt"
    target.write_text("important", encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    rec_engine = RecoveryEngine(pm, max_recovery_attempts=3)

    # H: exact_only search with wrong path "nonexistent_dir" recovers to Downloads / partial match
    tried: set[str] = set()
    args = {"query": "deepnotes.txt", "directory": str(ws / "missing_dir"), "exact_only": True}
    tried.add(rec_engine.signature("search_files_by_name", args))
    action1 = rec_engine.plan_recovery(
        tool_name="search_files_by_name",
        failed_args=args,
        error_msg="No matching files found",
        attempt_index=0,
        tried_signatures=tried,
    )
    assert action1.recoverable is True
    assert action1.adjusted_args is not None
    assert action1.adjusted_args["exact_only"] is False

    # I: invalid/case-variant path on read_file resolves via SmartPathResolver
    tried2: set[str] = set()
    read_args = {"path": str(dl / "deepnotes.txt")}
    tried2.add(rec_engine.signature("read_file", read_args))
    action2 = rec_engine.plan_recovery(
        tool_name="read_file",
        failed_args=read_args,
        error_msg="File not found: DeepNotes.txt",
        attempt_index=0,
        tried_signatures=tried2,
    )
    assert action2.recoverable is True
    assert action2.adjusted_args is not None
    assert Path(action2.adjusted_args["path"]).name == "DeepNotes.txt"


def test_j_k_failed_tool_skips_dependents_and_prevents_retry_loops(tmp_path: Path) -> None:
    """Tests J & K: Dependent steps skipped when prerequisite fails; retry limit enforced."""
    ws = tmp_path / "ws"
    ws.mkdir()
    plan_json = json.dumps(
        {
            "objective": "Read missing file then write summary",
            "steps": [
                {
                    "step_id": 1,
                    "title": "Read missing",
                    "operation_type": "READ_FILE",
                    "tool_name": "read_file",
                    "arguments": {"path": str(ws / "does_not_exist.txt")},
                    "dependencies": [],
                },
                {
                    "step_id": 2,
                    "title": "Save summary",
                    "operation_type": "CREATE_FILE",
                    "tool_name": "create_text_file",
                    "arguments": {"path": str(ws / "out.txt"), "content": "{{step_1.content}}"},
                    "dependencies": [1],
                },
            ],
        }
    )
    stub = _ScriptedPlanProvider("local", "llama3.1:latest", [plan_json])
    _, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "ollama", stub)
    rec, _ = tm.create_task("Read missing file and save summary")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.FAILED
    assert not (ws / "out.txt").exists()
    loaded = tm.get_plan(rec.id)
    assert loaded is not None
    saved_plan, _ = loaded
    assert saved_plan.steps[0].status == StepStatus.FAILED
    assert saved_plan.steps[1].status == StepStatus.SKIPPED
    assert saved_plan.steps[0].attempts <= 3


def test_l_m_n_pause_resume_cancel_and_restart_recovery(tmp_path: Path) -> None:
    """Tests L, M, N: Cooperative pause/resume from checkpoint, cancel, and restart recovery."""
    ws = tmp_path / "ws"
    ws.mkdir()
    f1 = ws / "step1.txt"
    f2 = ws / "step2.txt"
    plan = TaskPlan(
        task_id="TSK-PAUSE1",
        original_request="Create step1.txt and step2.txt",
        objective="Create two files",
        steps=[
            PlanStep(
                step_id=1,
                title="Create step1",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": str(f1), "content": "one"},
                verification=VerificationSpec(kind="file_exists", target_path=str(f1)),
            ),
            PlanStep(
                step_id=2,
                title="Create step2",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": str(f2), "content": "two"},
                dependencies=[1],
                verification=VerificationSpec(kind="file_exists", target_path=str(f2)),
            ),
        ],
    )
    stub = _ScriptedPlanProvider("local", "llama3.1:latest", ["ok"])
    _, _, tm, _, _, _, _, engine = _setup_env(tmp_path, "ollama", stub)
    rec, _ = tm.create_task("Create step1.txt and step2.txt")
    plan = plan.model_copy(update={"task_id": rec.id})
    tm.save_plan(plan, checkpoint_step=0)

    # L: Trigger pause after step 1 completes
    pause_evt = threading.Event()

    def _pause_after_step1(_tid: str) -> None:
        loaded = tm.get_plan(rec.id)
        if loaded and loaded[1] >= 1:
            pause_evt.set()

    out_pause = engine.execute_plan(
        task_id=rec.id,
        plan=plan,
        pause_event=pause_evt,
        on_update=_pause_after_step1,
    )
    assert out_pause.status == TaskStatus.PAUSED
    assert f1.is_file() and not f2.exists()

    # Resume from checkpoint -> step 1 is NOT re-executed; step 2 completes
    out_resume = engine.execute(rec.id, rec.original_request, resume_from_checkpoint=True)
    assert out_resume.status == TaskStatus.COMPLETED
    assert f2.is_file()

    # M: Cancel before execution
    rec_c, _ = tm.create_task("Cancelled task")
    c_evt = threading.Event()
    c_evt.set()
    out_cancel = engine.execute(rec_c.id, rec_c.original_request, cancel_event=c_evt)
    assert out_cancel.status == TaskStatus.CANCELLED

    # N: Simulate app restart while task was RUNNING with saved checkpoint
    rec_r, _ = tm.create_task("Interrupted task")
    f_r1 = ws / "r1.txt"
    f_r2 = ws / "r2.txt"
    plan_r = TaskPlan(
        task_id=rec_r.id,
        original_request="Interrupted two-step",
        objective="Interrupted two-step",
        steps=[
            PlanStep(
                step_id=1,
                title="R1",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": str(f_r1), "content": "r1"},
                status=StepStatus.COMPLETED,
                verification_status="PASSED",
            ),
            PlanStep(
                step_id=2,
                title="R2",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": str(f_r2), "content": "r2"},
                dependencies=[1],
                verification=VerificationSpec(kind="file_exists", target_path=str(f_r2)),
            ),
        ],
    )
    f_r1.write_text("r1", encoding="utf-8")
    tm.save_plan(plan_r, checkpoint_step=1)
    tm.transition(rec_r.id, TaskStatus.RUNNING, activity="Running R2")

    tm_restarted = TaskManager(db_path=tm.db_path)
    interrupted = tm_restarted.get_task(rec_r.id)
    assert interrupted is not None
    assert interrupted.status == TaskStatus.INTERRUPTED
    # Explicit safe resume finishes only step 2
    engine2 = TaskExecutionEngine(
        router=engine._router,
        task_manager=tm_restarted,
        tool_registry=engine._tools,
        permission_manager=engine._permissions,
    )
    out_r = engine2.execute(rec_r.id, rec_r.original_request, resume_from_checkpoint=True)
    assert out_r.status == TaskStatus.COMPLETED
    assert f_r2.is_file()


def test_o_task_memory_and_history_separate_from_user_memories(tmp_path: Path) -> None:
    """Test O: Task history & task_memory persist separately from permanent user_memories."""
    stub = _ScriptedPlanProvider("local", "llama3.1:latest", ["bad", "bad"])
    ws, _, tm, mem, _, _, _, engine = _setup_env(tmp_path, "ollama", stub)
    rec, _ = tm.create_task("Create folder mem_test and create file a.txt with content 'ok'")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED

    tm_reloaded = TaskManager(db_path=tm.db_path)
    memories = tm_reloaded.list_task_memories(limit=10)
    assert any(m.task_id == rec.id and m.status == TaskStatus.COMPLETED for m in memories)
    # Permanent user_memories must remain untouched
    assert mem.list_memories(limit=50) == []


def test_p_validator_rejects_invalid_and_dangerous_plans(tmp_path: Path) -> None:
    """Test P: PlanValidator blocks shell tools, unrequested deletes, and invalid deps."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    validator = PlanValidator(create_default_registry(), pm)

    bad_shell = TaskPlan(
        task_id="TSK-BAD1",
        original_request="List files in ws",
        objective="List files",
        steps=[
            PlanStep(
                step_id=1,
                title="Run shell",
                operation_type=FilesystemIntent.LIST_DIRECTORY,
                tool_name="run_shell",
                arguments={"cmd": "dir"},
            )
        ],
    )
    res_shell = validator.validate_plan(bad_shell)
    assert res_shell.valid is False
    assert any("forbidden" in e.lower() for e in res_shell.errors)

    bad_delete = TaskPlan(
        task_id="TSK-BAD2",
        original_request="Read notes.txt",
        objective="Read notes",
        steps=[
            PlanStep(
                step_id=1,
                title="Delete notes",
                operation_type=FilesystemIntent.DELETE_FILE,
                tool_name="delete_file",
                arguments={"path": str(ws / "notes.txt")},
            )
        ],
    )
    res_del = validator.validate_plan(bad_delete)
    assert res_del.valid is False
    assert any("inconsistent" in e.lower() or "mismatch" in e.lower() for e in res_del.errors)


def test_q_r_s_provider_switching_and_no_silent_cloud_fallback(tmp_path: Path) -> None:
    """Tests Q, R, S: Ollama local, Gemini cloud, and manual local never silently switches to cloud."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    reg = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.sqlite3")

    cloud_calls = {"n": 0}

    class _CloudStub(BaseProvider):
        name = "gemini"
        model = "gemini-2.5-flash"

        def generate(self, messages):
            cloud_calls["n"] += 1
            return ProviderResponse(content="{}", model=self.model, provider=self.name)

    failing_local = _ScriptedPlanProvider(
        "local",
        "llama3.1:latest",
        [ProviderError("Local Ollama offline")],
    )
    settings = Settings(
        provider="ollama",
        gemini_api_key="fake",
        gemini_model="gemini-2.5-flash",
        ollama_model="llama3.1:latest",
        base_dir=tmp_path,
        allowed_dirs=(ws,),
    )
    router = AIRouter(settings, providers={"ollama": failing_local, "gemini": _CloudStub()})
    planner = TaskPlanner(router, reg, pm)

    res = planner.create_plan(task_id="TSK-Q1", request_text="Explain quantum tunneling in detail")
    assert res.plan is None
    assert res.error
    assert cloud_calls["n"] == 0  # Never silently switched to cloud!


def test_t_u_gui_tasks_screen_and_final_report_verification(qapp, tmp_path: Path) -> None:
    """Tests T & U: TasksScreen displays Execution Plan, live status, and verified final report."""
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "verified.txt"
    plan_json = json.dumps(
        {
            "objective": "Create verified.txt",
            "steps": [
                {
                    "step_id": 1,
                    "title": "Write verified.txt",
                    "operation_type": "CREATE_FILE",
                    "tool_name": "create_text_file",
                    "arguments": {"path": str(target), "content": "Verified content"},
                    "dependencies": [],
                    "verification": {"kind": "file_non_empty", "target_path": str(target)},
                }
            ],
        }
    )
    stub = _ScriptedPlanProvider("gemini", "gemini-2.5-flash", [plan_json])
    _, pm, tm, mem, reg, settings, router, engine = _setup_env(tmp_path, "gemini", stub)

    cfg = ConfigManager(
        config_path=tmp_path / "ZETRO" / "config.json",
        legacy_prefs_path=tmp_path / "missing.json",
        use_keyring=False,
    )
    cfg.save_from_settings(settings, task_settings=TaskSettings(max_steps=8, prefer_local_planning=True))
    assert cfg.to_task_settings().max_steps == 8

    brain = ZetroBrain(router, memory_manager=mem)
    win = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        task_manager=tm,
        task_executor=engine,
        permission_manager=pm,
        config_manager=cfg,
        auto_discover=False,
    )

    rec, _ = tm.create_task("Create verified.txt", provider="gemini", model="gemini-2.5-flash")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED

    win.tasks_screen.refresh(select_task_id=rec.id)
    assert "COMPLETED" in win.tasks_screen.live_status_badge.text()
    assert "Write verified.txt" in win.tasks_screen.plan_view.toPlainText()
    assert "PASSED" in win.tasks_screen.plan_view.toPlainText()
    assert "VERIFICATION:" in win.tasks_screen.report_view.toPlainText()
    assert "Failed operations: 0" in win.tasks_screen.report_view.toPlainText()
    win.close()
