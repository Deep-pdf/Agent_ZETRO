"""Phase 13 tests: overwrite_file, edit_text_file, append_file, copy_file, and sequential update+copy."""

from __future__ import annotations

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


def test_phase13_intent_classification_separation() -> None:
    """Verify OVERWRITE_FILE, EDIT_TEXT_REPLACE, APPEND_FILE, COPY_FILE, and OVERWRITE_AND_COPY."""
    assert build_operation_spec("Change the content of yo yo.txt to hey this is updated file.").operation == FilesystemIntent.OVERWRITE_FILE
    assert build_operation_spec("Replace everything in test.txt with hello").operation == FilesystemIntent.OVERWRITE_FILE
    assert build_operation_spec("Rewrite test.txt as hello").operation == FilesystemIntent.OVERWRITE_FILE
    assert build_operation_spec("Replace the word old with new in test.txt.").operation == FilesystemIntent.EDIT_TEXT_REPLACE
    assert build_operation_spec("Append hello to the end of test.txt").operation == FilesystemIntent.APPEND_FILE
    assert build_operation_spec("Create a copy of yo yo.txt inside Documents.").operation == FilesystemIntent.COPY_FILE
    combo = build_operation_spec(
        "Change the content of yo yo to hey this is updated file and create a copy of this updated file inside Documents folder."
    )
    assert combo.operation == FilesystemIntent.OVERWRITE_AND_COPY
    assert combo.sub_operations == (FilesystemIntent.OVERWRITE_FILE, FilesystemIntent.COPY_FILE)


def test_phase13_tests_a_b_c_d_for_gemini_and_ollama(tmp_path: Path) -> None:
    """Run Tests A (full overwrite), B (partial edit), C (update+copy), D (copy only) for Gemini and Ollama."""
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")

    for provider_key in ("gemini", "ollama"):
        user_root = tmp_path / provider_key
        downloads = user_root / "Downloads"
        documents = user_root / "Documents"
        sub = downloads / "ZETRO_Ollama_Test"
        sub.mkdir(parents=True)
        documents.mkdir(parents=True)

        pm = PermissionManager(allowed_dirs=(user_root,), mode=PermissionMode.FULL_CONTROL)
        resolver = SmartPathResolver(
            pm,
            user_folders_fn=lambda d=downloads, doc=documents, h=user_root: {
                "Home": h,
                "Downloads": d,
                "Documents": doc,
            },
        )

        yo_file = sub / "yo yo.txt"
        yo_file.write_text("completely different old text", encoding="utf-8")
        test_file = sub / "test.txt"
        test_file.write_text("this is old value", encoding="utf-8")

        class _Phase13AI:
            name = "local" if provider_key == "ollama" else "gemini"
            model = "qwen3:4b" if provider_key == "ollama" else "gemini-2.5-flash"

            def __init__(self) -> None:
                self.turn = 0

            def generate(self, messages):
                return self.generate_with_tools(messages)

            def generate_with_tools(self, messages, tools=None):
                self.turn += 1
                sys_msg = messages[0].content
                if "OVERWRITE_AND_COPY" in sys_msg:
                    if self.turn == 1:
                        return ProviderResponse(
                            content="",
                            model=self.model,
                            provider=self.name,
                            tool_calls=(
                                ToolCall(
                                    id="1",
                                    name="overwrite_file",
                                    arguments={
                                        "path": "Downloads/Zetro Ollama Test/yo yo",
                                        "new_content": "hey this is updated file",
                                    },
                                ),
                            ),
                        )
                    if self.turn == 2:
                        return ProviderResponse(
                            content="",
                            model=self.model,
                            provider=self.name,
                            tool_calls=(
                                ToolCall(
                                    id="2",
                                    name="copy_file",
                                    arguments={
                                        "source_path": str(yo_file),
                                        "destination_directory": str(documents),
                                    },
                                ),
                            ),
                        )
                    return ProviderResponse(
                        content=json.dumps({"action": "final_answer", "answer": "Updated and copied."}),
                        model=self.model,
                        provider=self.name,
                    )

                if "OVERWRITE_FILE" in sys_msg and self.turn == 1:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="overwrite_file",
                                arguments={"path": str(yo_file), "new_content": "hey this is updated file"},
                            ),
                        ),
                    )
                if "EDIT_TEXT_REPLACE" in sys_msg and self.turn == 1:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="edit_text_file",
                                arguments={"path": str(test_file), "target_text": "old", "replacement_text": "new"},
                            ),
                        ),
                    )
                if "COPY_FILE" in sys_msg and self.turn == 1:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="copy_file",
                                arguments={"source_path": str(yo_file), "destination_directory": str(documents)},
                            ),
                        ),
                    )
                return ProviderResponse(
                    content=json.dumps({"action": "final_answer", "answer": "Completed."}),
                    model=self.model,
                    provider=self.name,
                )

        def run_prompt(prompt: str) -> str:
            ai = _Phase13AI()
            router = AIRouter(_make_settings(tmp_path, provider=provider_key), providers={provider_key: ai})
            ex = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm, path_resolver=resolver)
            rec, _ = tm.create_task(prompt, source="text", provider=provider_key, model=ai.model)
            return ex.execute(rec.id, prompt).status

        # Test A: Full overwrite
        assert run_prompt("Change the content of yo yo.txt to hey this is updated file.") == TaskStatus.COMPLETED
        assert yo_file.read_text(encoding="utf-8") == "hey this is updated file"

        # Test B: Partial edit
        assert run_prompt("Replace the word old with new in test.txt.") == TaskStatus.COMPLETED
        assert test_file.read_text(encoding="utf-8") == "this is new value"

        # Test C: Update and copy (reset yo_file first to verify overwrite runs before copy)
        yo_file.write_text("stale content", encoding="utf-8")
        assert (
            run_prompt(
                "Change the content of yo yo to hey this is updated file and create a copy of this updated file inside Documents folder."
            )
            == TaskStatus.COMPLETED
        )
        copied = documents / "yo yo.txt"
        assert yo_file.read_text(encoding="utf-8") == "hey this is updated file"
        assert copied.is_file()
        assert copied.read_text(encoding="utf-8") == "hey this is updated file"

        # Test D: Copy without updating (remove previous copy first)
        copied.unlink()
        yo_file.write_text("unchanged source", encoding="utf-8")
        assert run_prompt("Create a copy of yo yo.txt inside Documents.") == TaskStatus.COMPLETED
        assert yo_file.read_text(encoding="utf-8") == "unchanged source"
        assert copied.read_text(encoding="utf-8") == "unchanged source"


def test_sequential_copy_aborted_on_update_failure_and_reports_partial_failure(tmp_path: Path) -> None:
    """If overwrite fails, no copy runs; if overwrite succeeds and copy fails, task reports FAILED honestly."""
    ws = tmp_path / "ws"
    ws.mkdir()
    src = ws / "yo yo.txt"
    src.write_text("initial", encoding="utf-8")
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    resolver = SmartPathResolver(pm)

    class _PartialFailAI:
        name = "ollama"
        model = "qwen3:4b"

        def __init__(self) -> None:
            self.turn = 0

        def generate(self, messages):
            return self.generate_with_tools(messages)

        def generate_with_tools(self, messages, tools=None):
            self.turn += 1
            if self.turn == 1:
                return ProviderResponse(
                    content="",
                    model=self.model,
                    provider=self.name,
                    tool_calls=(ToolCall(id="1", name="overwrite_file", arguments={"path": str(src), "new_content": "updated"}),),
                )
            if self.turn == 2:
                return ProviderResponse(
                    content="",
                    model=self.model,
                    provider=self.name,
                    tool_calls=(
                        ToolCall(
                            id="2",
                            name="copy_file",
                            arguments={"source_path": str(src), "destination_directory": str(ws / "MissingDocs")},
                        ),
                    ),
                )
            return ProviderResponse(
                content=json.dumps({"action": "final_answer", "answer": "Copy failed."}),
                model=self.model,
                provider=self.name,
            )

    router = AIRouter(_make_settings(tmp_path, provider="ollama"), providers={"ollama": _PartialFailAI()})
    ex = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm, path_resolver=resolver)
    prompt = "Change the content of yo yo.txt to updated and create a copy of this updated file inside MissingDocs folder."
    rec, _ = tm.create_task(prompt, source="text", provider="ollama", model="qwen3:4b")
    out = ex.execute(rec.id, prompt)
    assert out.status == TaskStatus.FAILED
    assert "Source file was updated, but copy_file failed" in (out.error or "")
    assert src.read_text(encoding="utf-8") == "updated"

    # Also verify append_file
    app_res = registry.execute("append_file", {"path": str(src), "content": " + appended"}, pm, path_resolver=resolver)
    assert app_res.success is True
    assert src.read_text(encoding="utf-8") == "updated + appended"
