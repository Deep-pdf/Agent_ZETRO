"""Phase 22.1 regression tests A-L for continuous multi-step task execution."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
from typing import Sequence

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from memory.manager import MemoryManager
from providers.base_provider import BaseProvider, ChatMessage, ProviderResponse, ToolCall
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutionEngine
from tasks.manager import TaskManager
from tasks.models import PlanStep, StepStatus, TaskPlan, TaskStatus, VerificationSpec
from tasks.intent import FilesystemIntent
from tools.builtin_tools import create_default_registry


class _ScriptedProvider(BaseProvider):
    def __init__(self, name: str, model: str, replies: list[ProviderResponse | str]) -> None:
        self._name = name
        self._model = model
        self._replies = list(replies)
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        return self.generate_with_tools(messages)

    def generate_with_tools(self, messages: Sequence[ChatMessage], tools=None) -> ProviderResponse:
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._replies) - 1)
        item = self._replies[idx]
        if isinstance(item, ProviderResponse):
            return item
        return ProviderResponse(content=item, model=self._model, provider=self._name)


def _make_engine(
    tmp_path: Path,
    provider_key: str,
    stub: BaseProvider,
    mode: str = PermissionMode.FULL_CONTROL,
):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    docs = ws / "Documents"
    docs.mkdir(exist_ok=True)
    pm = PermissionManager(allowed_dirs=(ws,), mode=mode)
    tm = TaskManager(db_path=tmp_path / "tasks.sqlite3")
    mem = MemoryManager(db_path=tmp_path / "mem.sqlite3")
    reg = create_default_registry()
    settings = Settings(
        provider=provider_key,
        gemini_api_key="fake-gem" if provider_key == "gemini" else None,
        gemini_model="gemini-3.5-flash-lite",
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
        max_steps=12,
    )
    return ws, docs, pm, tm, mem, settings, router, engine


def test_a_create_folder_create_file_write_and_verify(tmp_path: Path) -> None:
    """TEST A: Exact multi-step folder + file + write + read/verify request."""
    stub = _ScriptedProvider("local", "llama3.1:latest", ["ok"])
    _, docs, _, tm, _, _, _, engine = _make_engine(tmp_path, "ollama", stub)

    req = "Create a folder called ZETRO_Test in Documents, create a notes.txt file inside it and write Hello from ZETRO."
    rec, _ = tm.create_task(req, provider="ollama", model="llama3.1:latest")
    out = engine.execute(rec.id, rec.original_request)

    assert out.status == TaskStatus.COMPLETED
    target_dir = docs / "ZETRO_Test"
    notes = target_dir / "notes.txt"
    assert target_dir.is_dir()
    assert notes.is_file()
    assert notes.read_text(encoding="utf-8") == "Hello from ZETRO"


def test_b_create_folder_and_three_files_sequentially(tmp_path: Path) -> None:
    """TEST B: Create folder -> create three files sequentially -> verify all three."""
    stub = _ScriptedProvider("local", "llama3.1:latest", ["ok"])
    ws, _, _, tm, _, _, _, engine = _make_engine(tmp_path, "ollama", stub)

    req = "Create a folder called batch_dir, create a.txt, b.txt and c.txt inside it and verify."
    rec, _ = tm.create_task(req)
    out = engine.execute(rec.id, rec.original_request)

    assert out.status == TaskStatus.COMPLETED
    for fn in ("a.txt", "b.txt", "c.txt"):
        p = ws / "batch_dir" / fn
        assert p.is_file()
        assert p.stat().st_size > 0


def test_c_create_folder_create_file_append_and_verify(tmp_path: Path) -> None:
    """TEST C: Create folder -> create file -> append content -> verify final content."""
    stub = _ScriptedProvider("local", "llama3.1:latest", ["ok"])
    ws, _, _, tm, _, _, _, engine = _make_engine(tmp_path, "ollama", stub)

    req = "Create a folder called logs_dir, create app.log with content 'Line 1', append 'Line 2' and verify."
    rec, _ = tm.create_task(req)
    out = engine.execute(rec.id, rec.original_request)

    assert out.status == TaskStatus.COMPLETED
    log_file = ws / "logs_dir" / "app.log"
    assert log_file.is_file()
    content = log_file.read_text(encoding="utf-8")
    assert "Line 1" in content
    assert "Line 2" in content


def test_d_create_folder_create_file_copy_and_verify_both(tmp_path: Path) -> None:
    """TEST D: Create folder -> create file -> copy file to another folder -> verify both copies."""
    stub = _ScriptedProvider("local", "llama3.1:latest", ["ok"])
    ws, _, _, tm, _, _, _, engine = _make_engine(tmp_path, "ollama", stub)

    req = "Create a folder called src_box, create data.txt with content 'Alpha', copy it to dst_box and verify."
    rec, _ = tm.create_task(req)
    out = engine.execute(rec.id, rec.original_request)

    assert out.status == TaskStatus.COMPLETED
    f_src = ws / "src_box" / "data.txt"
    f_dst = ws / "dst_box" / "data.txt"
    assert f_src.is_file() and f_dst.is_file()
    assert f_src.read_text(encoding="utf-8") == "Alpha"
    assert f_dst.read_text(encoding="utf-8") == "Alpha"


def test_e_step1_succeeds_step2_fails_not_marked_completed(tmp_path: Path) -> None:
    """TEST E: First step succeeds, second fails -> PARTIALLY COMPLETED (never COMPLETED)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    good_dir = ws / "ok_folder"
    plan_json = json.dumps(
        {
            "objective": "Create folder then read missing file",
            "steps": [
                {
                    "step_id": 1,
                    "title": "Create ok_folder",
                    "operation_type": "CREATE_DIRECTORY",
                    "tool_name": "create_directory",
                    "arguments": {"path": str(good_dir)},
                    "dependencies": [],
                },
                {
                    "step_id": 2,
                    "title": "Read missing file",
                    "operation_type": "READ_FILE",
                    "tool_name": "read_file",
                    "arguments": {"path": str(ws / "missing_file.txt")},
                    "dependencies": [1],
                },
            ],
        }
    )
    stub = _ScriptedProvider("gemini", "gemini-3.5-flash-lite", [plan_json])
    _, _, _, tm, _, _, _, engine = _make_engine(tmp_path, "gemini", stub)

    rec, _ = tm.create_task("Create ok_folder and read missing_file.txt")
    out = engine.execute(rec.id, rec.original_request)

    assert out.status == TaskStatus.PARTIALLY_COMPLETED
    assert out.status != TaskStatus.COMPLETED
    assert good_dir.is_dir()
    persisted = tm.get_task(rec.id)
    assert persisted is not None and persisted.status == TaskStatus.PARTIALLY_COMPLETED


def test_f_g_h_pause_resume_cancel_and_restart_resume(tmp_path: Path) -> None:
    """TESTS F, G, H: Pause after step 1 & resume; cancel after step 1; restart recovery & resume."""
    ws = tmp_path / "ws"
    ws.mkdir()
    f1 = ws / "step1_dir"
    f2 = f1 / "notes.txt"
    plan = TaskPlan(
        task_id="TSK-F1",
        original_request="Create folder and notes.txt",
        objective="Create folder and notes.txt",
        steps=[
            PlanStep(
                step_id=1,
                title="Create step1_dir",
                operation_type=FilesystemIntent.CREATE_DIRECTORY,
                tool_name="create_directory",
                arguments={"path": str(f1)},
                verification=VerificationSpec(kind="dir_exists", target_path="{{step_1.created_path}}"),
            ),
            PlanStep(
                step_id=2,
                title="Create notes.txt",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": "{{step_1.created_path}}/notes.txt", "content": "Resumed!", "overwrite": True},
                dependencies=[1],
                verification=VerificationSpec(kind="content_contains", target_path="{{step_2.file_path}}", expected_text="Resumed!"),
            ),
        ],
    )
    stub = _ScriptedProvider("local", "llama3.1:latest", ["ok"])
    _, _, _, tm, _, _, _, engine = _make_engine(tmp_path, "ollama", stub)
    rec, _ = tm.create_task("Create folder and notes.txt")
    plan = plan.model_copy(update={"task_id": rec.id})
    tm.save_plan(plan, checkpoint_step=0)

    # F: Pause after step 1
    pause_evt = threading.Event()
    def _on_upd(_tid: str) -> None:
        loaded = tm.get_plan(rec.id)
        if loaded and loaded[1] >= 1:
            pause_evt.set()

    out_p = engine.execute_plan(task_id=rec.id, plan=plan, pause_event=pause_evt, on_update=_on_upd)
    assert out_p.status == TaskStatus.PAUSED
    assert f1.is_dir() and not f2.exists()

    out_r = engine.execute(rec.id, rec.original_request, resume_from_checkpoint=True)
    assert out_r.status == TaskStatus.COMPLETED
    assert f2.read_text(encoding="utf-8") == "Resumed!"

    # G: Cancel after step 1 -> step 2 never executes
    rec_c, _ = tm.create_task("Cancel after step 1")
    c_dir = ws / "cancel_dir"
    c_file = c_dir / "never.txt"
    plan_c = TaskPlan(
        task_id=rec_c.id,
        original_request="Cancel test",
        objective="Cancel test",
        steps=[
            PlanStep(
                step_id=1,
                title="Create cancel_dir",
                operation_type=FilesystemIntent.CREATE_DIRECTORY,
                tool_name="create_directory",
                arguments={"path": str(c_dir)},
            ),
            PlanStep(
                step_id=2,
                title="Create never.txt",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": str(c_file), "content": "no"},
                dependencies=[1],
            ),
        ],
    )
    c_evt = threading.Event()
    def _cancel_after_1(_tid: str) -> None:
        loaded = tm.get_plan(rec_c.id)
        if loaded and loaded[1] >= 1:
            c_evt.set()
    out_c = engine.execute_plan(task_id=rec_c.id, plan=plan_c, cancel_event=c_evt, on_update=_cancel_after_1)
    assert out_c.status == TaskStatus.CANCELLED
    assert c_dir.is_dir() and not c_file.exists()

    # H: Restart with interrupted task and safely resume
    rec_h, _ = tm.create_task("Restart resume test")
    h_dir = ws / "h_dir"
    h_dir.mkdir()
    h_file = h_dir / "after_restart.txt"
    plan_h = TaskPlan(
        task_id=rec_h.id,
        original_request="Restart resume",
        objective="Restart resume",
        steps=[
            PlanStep(
                step_id=1,
                title="Create h_dir",
                operation_type=FilesystemIntent.CREATE_DIRECTORY,
                tool_name="create_directory",
                arguments={"path": str(h_dir)},
                status=StepStatus.COMPLETED,
                verification_status="PASSED",
            ),
            PlanStep(
                step_id=2,
                title="Create after_restart.txt",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": str(h_file), "content": "After restart"},
                dependencies=[1],
                verification=VerificationSpec(kind="file_exists", target_path=str(h_file)),
            ),
        ],
        context={"step_outputs": {"1": {"path": str(h_dir), "created_path": str(h_dir)}}},
    )
    tm.save_plan(plan_h, checkpoint_step=1)
    tm.transition(rec_h.id, TaskStatus.RUNNING, activity="Running")

    tm2 = TaskManager(db_path=tm.db_path)
    assert tm2.get_task(rec_h.id).status == TaskStatus.INTERRUPTED
    eng2 = TaskExecutionEngine(router=engine._router, task_manager=tm2, tool_registry=engine._tools, permission_manager=engine._permissions)
    out_h = eng2.execute(rec_h.id, rec_h.original_request, resume_from_checkpoint=True)
    assert out_h.status == TaskStatus.COMPLETED
    assert h_file.read_text(encoding="utf-8") == "After restart"


def test_i_j_reactive_multi_turn_tool_loop_nudge_and_cloud_parity(tmp_path: Path) -> None:
    """TESTS I & J: Reactive multi-turn tool loop continues after step 1 and nudges premature stop."""
    ws = tmp_path / "ws"
    ws.mkdir()
    folder = ws / "ReactiveDir"
    note = folder / "note.txt"

    # Simulate a model that calls create_directory, then tries to stop with plain text,
    # gets nudged, and then calls create_text_file + final_answer!
    replies = [
        ProviderResponse(
            content="",
            model="gemini-3.5-flash-lite",
            provider="gemini",
            tool_calls=(ToolCall(id="c1", name="create_directory", arguments={"path": str(folder)}),),
        ),
        ProviderResponse(
            content="I created the folder.",  # premature conversational reply!
            model="gemini-3.5-flash-lite",
            provider="gemini",
        ),
        ProviderResponse(
            content="",
            model="gemini-3.5-flash-lite",
            provider="gemini",
            tool_calls=(ToolCall(id="c2", name="create_text_file", arguments={"path": str(note), "content": "Continued!"}),),
        ),
        ProviderResponse(
            content=json.dumps({"action": "final_answer", "answer": "All done."}),
            model="gemini-3.5-flash-lite",
            provider="gemini",
        ),
    ]
    stub = _ScriptedProvider("gemini", "gemini-3.5-flash-lite", replies)
    _, _, _, tm, _, _, _, engine = _make_engine(tmp_path, "gemini", stub)

    rec, _ = tm.create_task("Create folder ReactiveDir and create note.txt with content 'Continued!'")
    out = engine.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED
    assert folder.is_dir()
    assert note.read_text(encoding="utf-8") == "Continued!"


def test_k_l_gui_live_step_progress_and_independent_permissions(qapp, tmp_path: Path) -> None:
    """TESTS K & L: TasksScreen shows live [i/N] steps; permissions checked independently per step."""
    ws = tmp_path / "ws"
    ws.mkdir()
    d = ws / "PermDir"
    f = d / "secret.txt"
    plan_json = json.dumps(
        {
            "objective": "Create PermDir and secret.txt",
            "steps": [
                {
                    "step_id": 1,
                    "title": "Create PermDir",
                    "operation_type": "CREATE_DIRECTORY",
                    "tool_name": "create_directory",
                    "arguments": {"path": str(d)},
                    "dependencies": [],
                },
                {
                    "step_id": 2,
                    "title": "Create secret.txt",
                    "operation_type": "CREATE_FILE",
                    "tool_name": "create_text_file",
                    "arguments": {"path": str(f), "content": "Protected"},
                    "dependencies": [1],
                },
            ],
        }
    )
    stub = _ScriptedProvider("gemini", "gemini-3.5-flash-lite", [plan_json])
    _, _, pm, tm, mem, settings, router, engine = _make_engine(
        tmp_path, "gemini", stub, mode=PermissionMode.ASK_EVERY_TIME
    )
    win = ZetroMainWindow(
        settings=settings,
        brain=ZetroBrain(router, memory_manager=mem),
        theme=ThemeConfig(typing_animation_enabled=False),
        task_manager=tm,
        task_executor=engine,
        permission_manager=pm,
        auto_discover=False,
    )

    rec, _ = tm.create_task("Create PermDir and secret.txt")
    seen_approvals: list[str] = []

    def _approve_each(tid: str) -> None:
        pending = [a for a in tm.list_approvals(tid) if a.decision == "PENDING"]
        for a in pending:
            seen_approvals.append(a.action_name)
            tm.resolve_approval(a.id, True)
            engine.approval_coordinator.resolve(a.id, True)

    out = engine.execute(rec.id, rec.original_request, on_approval_requested=_approve_each)
    assert out.status == TaskStatus.COMPLETED
    assert seen_approvals == ["create_directory", "create_text_file"]

    win.tasks_screen.refresh(select_task_id=rec.id)
    tl_text = win.tasks_screen.timeline_view.toPlainText()
    assert "[1/2] Create PermDir — COMPLETED" in tl_text
    assert "[2/2] Create secret.txt — COMPLETED" in tl_text
    win.close()
