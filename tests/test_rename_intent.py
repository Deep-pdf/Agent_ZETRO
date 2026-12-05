"""Tests for filesystem intent classification, rename/move tools, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from config.settings import Settings
from core.router import AIRouter
from providers.base_provider import ProviderResponse, ToolCall
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.intent import (
    FilesystemIntent,
    classify_filesystem_intent,
    validate_tool_for_intent,
)
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_settings(tmp_path: Path, provider: str = "ollama") -> Settings:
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


def test_intent_classification_distinguishes_rename_edit_move_and_ambiguous() -> None:
    """Verify intent classification separates rename, edit, move, create, delete, and ambiguous."""
    assert classify_filesystem_intent("Rename test.txt to updated.txt").intent == FilesystemIntent.RENAME_FILE
    assert classify_filesystem_intent("Change the name of test.txt").intent == FilesystemIntent.RENAME_FILE
    assert classify_filesystem_intent("Call this file updated.txt instead").intent == FilesystemIntent.RENAME_FILE
    assert classify_filesystem_intent("Rename the folder OldDocs to NewDocs").intent == FilesystemIntent.RENAME_DIRECTORY
    assert classify_filesystem_intent("Move test.txt into Documents").intent == FilesystemIntent.MOVE_FILE
    assert classify_filesystem_intent("Move the folder Logs into Archive").intent == FilesystemIntent.MOVE_DIRECTORY
    assert classify_filesystem_intent("Change the text inside test.txt").intent == FilesystemIntent.OVERWRITE_FILE
    assert classify_filesystem_intent("Replace the contents of test.txt").intent == FilesystemIntent.OVERWRITE_FILE
    assert classify_filesystem_intent("Rewrite test.txt with hello").intent == FilesystemIntent.OVERWRITE_FILE
    assert classify_filesystem_intent("Replace the word old with new in test.txt").intent == FilesystemIntent.EDIT_TEXT_REPLACE
    assert classify_filesystem_intent("Create a file called notes.txt").intent == FilesystemIntent.CREATE_FILE
    assert classify_filesystem_intent("Delete test.txt").intent == FilesystemIntent.DELETE_FILE
    assert classify_filesystem_intent("Change the file test.txt").intent == FilesystemIntent.AMBIGUOUS


def test_operation_tool_compatibility_guard() -> None:
    """Verify incompatible tools are rejected for RENAME_FILE and EDIT_FILE_CONTENT."""
    ok, _ = validate_tool_for_intent(FilesystemIntent.RENAME_FILE, "rename_file")
    assert ok is True
    bad_ok, err = validate_tool_for_intent(FilesystemIntent.RENAME_FILE, "edit_text_file")
    assert bad_ok is False
    assert "Operation mismatch" in err

    ok2, _ = validate_tool_for_intent(FilesystemIntent.EDIT_FILE_CONTENT, "edit_text_file")
    assert ok2 is True
    bad_ok2, _ = validate_tool_for_intent(FilesystemIntent.EDIT_FILE_CONTENT, "rename_file")
    assert bad_ok2 is False


def test_rename_file_and_directory_variants_and_sha256(tmp_path: Path) -> None:
    """Test file rename (spaces, case-only, extension preservation), collision, missing, and directory rename."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    resolver = SmartPathResolver(pm)

    payload = "Immutable content line 1\nLine 2"

    # 1. Rename file + preserve extension when omitted
    f1 = ws / "test.txt"
    f1.write_text(payload, encoding="utf-8")
    expected_sha = _sha256_bytes(f1.read_bytes())
    r1 = registry.execute(
        "rename_file",
        {"source_path": str(f1), "new_name": "updated"},
        pm,
        path_resolver=resolver,
    )
    assert r1.success is True
    f2 = ws / "updated.txt"
    assert not f1.exists()
    assert f2.is_file()
    assert r1.output["sha256"] == expected_sha
    assert r1.output["sha256_verified"] is True

    # 2. Rename file with spaces in its name
    r2 = registry.execute(
        "rename_file",
        {"source_path": str(f2), "new_name": "My Updated Script.txt"},
        pm,
        path_resolver=resolver,
    )
    assert r2.success is True
    f3 = ws / "My Updated Script.txt"
    assert f3.is_file()
    assert f3.read_text(encoding="utf-8") == payload

    # 3. Case-only rename on Windows/POSIX
    r3 = registry.execute(
        "rename_file",
        {"source_path": str(f3), "new_name": "my updated script.txt"},
        pm,
        path_resolver=resolver,
    )
    assert r3.success is True
    assert r3.output["sha256"] == expected_sha

    # 4. Collision check
    other = ws / "taken.txt"
    other.write_text("other", encoding="utf-8")
    r_col = registry.execute(
        "rename_file",
        {"source_path": str(ws / "my updated script.txt"), "new_name": "taken.txt"},
        pm,
        path_resolver=resolver,
    )
    assert r_col.success is False
    assert "already exists" in (r_col.error or "").lower()

    # 5. Missing file check
    r_miss = registry.execute(
        "rename_file",
        {"source_path": str(ws / "missing.txt"), "new_name": "new.txt"},
        pm,
        path_resolver=resolver,
    )
    assert r_miss.success is False

    # 6. Rename directory
    d1 = ws / "Old Folder"
    d1.mkdir()
    r_dir = registry.execute(
        "rename_directory",
        {"source_path": str(d1), "new_name": "New_Folder"},
        pm,
        path_resolver=resolver,
    )
    assert r_dir.success is True
    assert (ws / "New_Folder").is_dir()
    assert not d1.exists()


def test_move_file_preserves_sha256_and_edit_preserves_filename(tmp_path: Path) -> None:
    """move_file preserves SHA-256; edit_text_file modifies content without changing filename."""
    ws = tmp_path / "ws"
    ws.mkdir()
    dest = ws / "Archive"
    dest.mkdir()
    f = ws / "report.txt"
    f.write_text("alpha", encoding="utf-8")
    sha = _sha256_bytes(b"alpha")

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    resolver = SmartPathResolver(pm)

    r_move = registry.execute(
        "move_file",
        {"source_path": str(f), "destination_directory": str(dest)},
        pm,
        path_resolver=resolver,
    )
    assert r_move.success is True
    moved = dest / "report.txt"
    assert moved.is_file() and not f.exists()
    assert r_move.output["sha256"] == sha

    r_edit = registry.execute(
        "edit_text_file",
        {"path": str(moved), "target_text": "alpha", "replacement_text": "beta"},
        pm,
        path_resolver=resolver,
    )
    assert r_edit.success is True
    assert moved.name == "report.txt"
    assert moved.read_text(encoding="utf-8") == "beta"


def test_executor_rejects_mismatched_tools_and_unifies_gemini_and_ollama(tmp_path: Path) -> None:
    """Both Gemini and Ollama reject edit_text_file on rename and rename_file on edit, then succeed with the right tool."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    resolver = SmartPathResolver(pm)

    for provider_key in ("gemini", "ollama"):
        target = ws / f"{provider_key}_note.txt"
        original_text = "Do not touch this content!"
        target.write_text(original_text, encoding="utf-8")
        sha_before = _sha256_bytes(original_text.encode("utf-8"))
        turn = {"n": 0}

        class _BadThenGoodRenameAI:
            name = "local" if provider_key == "ollama" else "gemini"
            model = "qwen3:4b" if provider_key == "ollama" else "gemini-2.5-flash"

            def generate(self, messages):
                return self.generate_with_tools(messages)

            def generate_with_tools(self, messages, tools=None):
                turn["n"] += 1
                if turn["n"] == 1:
                    # Wrongly tries edit_text_file on a rename request!
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="edit_text_file",
                                arguments={"path": str(target), "new_content": "WRONG"},
                            ),
                        ),
                    )
                if turn["n"] == 2:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="2",
                                name="rename_file",
                                arguments={"source_path": str(target), "new_name": f"{provider_key}_renamed.txt"},
                            ),
                        ),
                    )
                return ProviderResponse(
                    content=json.dumps({"action": "final_answer", "answer": "Renamed safely."}),
                    model=self.model,
                    provider=self.name,
                )

        router = AIRouter(
            _make_settings(tmp_path, provider=provider_key),
            providers={provider_key: _BadThenGoodRenameAI()},
        )
        executor = TaskExecutor(
            router=router,
            task_manager=tm,
            tool_registry=registry,
            permission_manager=pm,
            path_resolver=resolver,
        )
        rec, _ = tm.create_task(
            f"Rename {target.name} to {provider_key}_renamed.txt",
            source="text",
            provider=provider_key,
            model=_BadThenGoodRenameAI.model,
        )
        out = executor.execute(rec.id, rec.original_request)
        assert out.status == TaskStatus.COMPLETED
        renamed_path = ws / f"{provider_key}_renamed.txt"
        assert renamed_path.is_file() and not target.exists()
        assert renamed_path.read_text(encoding="utf-8") == original_text
        assert _sha256_bytes(renamed_path.read_bytes()) == sha_before
        persisted = tm.get_task(rec.id)
        assert persisted is not None
        assert "SHA-256 unchanged" in (persisted.final_report or "")

    # Also verify rename_file is rejected on an EDIT_FILE_CONTENT request
    edit_target = ws / "stay_named.txt"
    edit_target.write_text("before", encoding="utf-8")

    class _BadEditAI:
        name = "local"
        model = "qwen3:4b"

        def generate(self, messages):
            return self.generate_with_tools(messages)

        def generate_with_tools(self, messages, tools=None):
            return ProviderResponse(
                content="",
                model=self.model,
                provider=self.name,
                tool_calls=(
                    ToolCall(
                        id="1",
                        name="rename_file",
                        arguments={"source_path": str(edit_target), "new_name": "renamed.txt"},
                    ),
                ),
            )

    router2 = AIRouter(_make_settings(tmp_path, provider="ollama"), providers={"ollama": _BadEditAI()})
    ex2 = TaskExecutor(router=router2, task_manager=tm, tool_registry=registry, permission_manager=pm, path_resolver=resolver, max_steps=1)
    rec2, _ = tm.create_task("Change the text inside stay_named.txt to after", source="text", provider="ollama", model="qwen3:4b")
    out2 = ex2.execute(rec2.id, rec2.original_request)
    assert out2.status == TaskStatus.FAILED
    assert edit_target.is_file()
    assert not (ws / "renamed.txt").exists()
