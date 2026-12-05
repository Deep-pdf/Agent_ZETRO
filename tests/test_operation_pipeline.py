"""Regression tests for single authoritative OperationSpec pipeline (Gemini + Ollama)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from config.settings import Settings
from core.router import AIRouter
from providers.base_provider import ProviderResponse, ToolCall
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.intent import FilesystemIntent, build_operation_spec
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


def _make_settings(tmp_path: Path, provider: str = "gemini") -> Settings:
    return Settings(
        app_name="ZETRO",
        provider=provider,
        gemini_api_key="fake-key",
        gemini_model="gemini-2.5-flash",
        openai_api_key="",
        openai_model="gpt-4o-mini",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3:4b",
        log_level="INFO",
        log_dir=tmp_path / "logs",
        db_path=tmp_path / "mem.db",
        base_dir=tmp_path,
        allowed_dirs=(tmp_path,),
        require_confirmation=True,
    )


def test_rename_natural_language_variations_and_operation_spec() -> None:
    """Requests with 'change', 'update', 'modify', or 'call it' targeting a name classify as RENAME_FILE."""
    for req in (
        "Rename test.txt to updated.txt.",
        "Update the filename of test.txt to updated.txt",
        "Modify the file's name and call it updated.txt",
        "Change the name of test.txt to updated.txt",
    ):
        spec = build_operation_spec(req)
        assert spec.operation == FilesystemIntent.RENAME_FILE, f"Failed on: {req}"
        assert "rename_file" in spec.allowed_tools
        assert "edit_text_file" not in spec.allowed_tools

    edit_spec = build_operation_spec("Change the contents of test.txt to Hello ZETRO.")
    assert edit_spec.operation == FilesystemIntent.OVERWRITE_FILE
    assert "overwrite_file" in edit_spec.allowed_tools
    assert "rename_file" not in edit_spec.allowed_tools

    move_spec = build_operation_spec("Move test.txt into Documents.")
    assert move_spec.operation == FilesystemIntent.MOVE_FILE
    assert "move_file" in move_spec.allowed_tools

    dir_spec = build_operation_spec("Rename the folder OldDir to NewDir.")
    assert dir_spec.operation == FilesystemIntent.RENAME_DIRECTORY
    assert "rename_directory" in dir_spec.allowed_tools

    gen_spec = build_operation_spec("Summarize my system health status.")
    assert gen_spec.operation == FilesystemIntent.GENERAL

    amb_spec = build_operation_spec("Change the file test.txt")
    assert amb_spec.operation == FilesystemIntent.AMBIGUOUS
    assert amb_spec.clarification_question


def test_tests_a_b_c_and_tool_schema_filtering_for_gemini_and_ollama(tmp_path: Path) -> None:
    """Verify Test A (Rename), Test B (Edit), Test C (Move) for both Gemini and Ollama."""
    ws = tmp_path / "ws"
    ws.mkdir()
    docs = ws / "Documents"
    docs.mkdir()

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    resolver = SmartPathResolver(pm)

    for provider_key in ("gemini", "ollama"):
        sub = ws / provider_key
        sub.mkdir()
        src_file = sub / "test.txt"
        src_file.write_text("Initial", encoding="utf-8")

        seen_tool_names: list[list[str]] = []

        class _ScriptedAI:
            name = "local" if provider_key == "ollama" else "gemini"
            model = "qwen3:4b" if provider_key == "ollama" else "gemini-2.5-flash"

            def __init__(self) -> None:
                self.mode = ""
                self.calls = 0

            def generate(self, messages):
                return self.generate_with_tools(messages)

            def generate_with_tools(self, messages, tools=None):
                self.calls += 1
                if tools:
                    seen_tool_names.append([t["function"]["name"] for t in tools])
                sys_msg = messages[0].content
                if self.calls == 1:
                    if "RENAME_FILE" in sys_msg:
                        return ProviderResponse(
                            content="",
                            model=self.model,
                            provider=self.name,
                            tool_calls=(
                                ToolCall(
                                    id="1",
                                    name="rename_file",
                                    arguments={"source_path": str(src_file), "new_name": "updated.txt"},
                                ),
                            ),
                        )
                    if "OVERWRITE_FILE" in sys_msg:
                        return ProviderResponse(
                            content="",
                            model=self.model,
                            provider=self.name,
                            tool_calls=(
                                ToolCall(
                                    id="1",
                                    name="overwrite_file",
                                    arguments={"path": str(sub / "updated.txt"), "new_content": "Hello ZETRO"},
                                ),
                            ),
                        )
                    if "MOVE_FILE" in sys_msg:
                        return ProviderResponse(
                            content="",
                            model=self.model,
                            provider=self.name,
                            tool_calls=(
                                ToolCall(
                                    id="1",
                                    name="move_file",
                                    arguments={
                                        "source_path": str(sub / "updated.txt"),
                                        "destination_directory": str(docs),
                                    },
                                ),
                            ),
                        )
                return ProviderResponse(
                    content=json.dumps({"action": "final_answer", "answer": "Done."}),
                    model=self.model,
                    provider=self.name,
                )

        # Test A: Rename test.txt to updated.txt
        ai_a = _ScriptedAI()
        router = AIRouter(_make_settings(tmp_path, provider=provider_key), providers={provider_key: ai_a})
        ex = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm, path_resolver=resolver)
        rec_a, _ = tm.create_task("Rename test.txt to updated.txt.", source="text", provider=provider_key, model=ai_a.model)
        out_a = ex.execute(rec_a.id, rec_a.original_request)
        assert out_a.status == TaskStatus.COMPLETED
        assert (sub / "updated.txt").is_file() and not src_file.exists()
        assert "edit_text_file" in seen_tool_names[-1]
        assert "rename_file" in seen_tool_names[-1]

        # Test B: Edit contents of updated.txt to Hello ZETRO (verifies no stale RENAME_FILE intent!)
        ai_b = _ScriptedAI()
        ex.update_router(AIRouter(_make_settings(tmp_path, provider=provider_key), providers={provider_key: ai_b}))
        rec_b, _ = tm.create_task("Change the contents of updated.txt to Hello ZETRO.", source="text", provider=provider_key, model=ai_b.model)
        out_b = ex.execute(rec_b.id, rec_b.original_request)
        assert out_b.status == TaskStatus.COMPLETED
        assert (sub / "updated.txt").read_text(encoding="utf-8") == "Hello ZETRO"
        assert "rename_file" in seen_tool_names[-1]
        assert "overwrite_file" in seen_tool_names[-1]

        # Test C: Move updated.txt into Documents
        ai_c = _ScriptedAI()
        ex.update_router(AIRouter(_make_settings(tmp_path, provider=provider_key), providers={provider_key: ai_c}))
        rec_c, _ = tm.create_task("Move updated.txt into Documents.", source="text", provider=provider_key, model=ai_c.model)
        out_c = ex.execute(rec_c.id, rec_c.original_request)
        assert out_c.status == TaskStatus.COMPLETED
        moved_target = docs / "updated.txt"
        assert moved_target.is_file()
        assert moved_target.read_text(encoding="utf-8") == "Hello ZETRO"
        moved_target.unlink()


def test_concurrent_tasks_do_not_leak_intent(tmp_path: Path) -> None:
    """Multiple tasks running concurrently must keep isolated OperationSpec instances."""
    ws = tmp_path / "ws"
    ws.mkdir()
    f_rename = ws / "alpha.txt"
    f_rename.write_text("keep me", encoding="utf-8")
    f_edit = ws / "beta.txt"
    f_edit.write_text("old", encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    resolver = SmartPathResolver(pm)

    class _ConcurrentAI:
        name = "gemini"
        model = "gemini-2.5-flash"

        def generate(self, messages):
            return self.generate_with_tools(messages)

        def generate_with_tools(self, messages, tools=None):
            sys_msg = messages[0].content
            if any(m.role == "tool" for m in messages):
                return ProviderResponse(
                    content=json.dumps({"action": "final_answer", "answer": "ok"}),
                    model=self.model,
                    provider=self.name,
                )
            if "RENAME_FILE" in sys_msg:
                return ProviderResponse(
                    content="",
                    model=self.model,
                    provider=self.name,
                    tool_calls=(ToolCall(id="1", name="rename_file", arguments={"source_path": str(f_rename), "new_name": "alpha_new.txt"}),),
                )
            return ProviderResponse(
                content="",
                model=self.model,
                provider=self.name,
                tool_calls=(ToolCall(id="1", name="overwrite_file", arguments={"path": str(f_edit), "new_content": "new"}),),
            )

    router = AIRouter(_make_settings(tmp_path, provider="gemini"), providers={"gemini": _ConcurrentAI()})
    ex = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm, path_resolver=resolver)

    r1, _ = tm.create_task("Rename alpha.txt to alpha_new.txt", source="text", provider="gemini", model="gemini-2.5-flash")
    r2, _ = tm.create_task("Change the contents of beta.txt to new", source="text", provider="gemini", model="gemini-2.5-flash")

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(ex.execute, r1.id, r1.original_request)
        fut2 = pool.submit(ex.execute, r2.id, r2.original_request)
        out1 = fut1.result()
        out2 = fut2.result()

    assert out1.status == TaskStatus.COMPLETED
    assert out2.status == TaskStatus.COMPLETED
    assert (ws / "alpha_new.txt").read_text(encoding="utf-8") == "keep me"
    assert f_edit.read_text(encoding="utf-8") == "new"
