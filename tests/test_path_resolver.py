"""Tests for SmartPathResolver, FilesystemContext, PathSelectionDialog, and safe edit_text_file."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import QDialog
import pytest

from config.settings import Settings
from core.router import AIRouter
from interface.approval_dialog import PathSelectionDialog
from providers.base_provider import ProviderResponse, ToolCall
from security.path_resolver import FilesystemContext, SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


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


def test_smart_resolver_spaces_underscores_hyphens_and_exact_failure_case(tmp_path: Path) -> None:
    """Resolve ZETRO_Ollama_Test/test.txt from spaces, hyphens, case differences, and merged stem."""
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    folder = downloads / "ZETRO_Ollama_Test"
    folder.mkdir()
    target = folder / "test.txt"
    target.write_text("initial content", encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL)
    resolver = SmartPathResolver(
        pm,
        user_folders_fn=lambda: {"Home": tmp_path, "Downloads": downloads},
    )

    for variant in (
        str(downloads / "ZETRO_Ollama_Test" / "test.txt"),
        str(downloads / "Zetro Ollama Test" / "test.txt"),
        str(downloads / "zetro-ollama-test" / "test"),
        "Downloads/Zetro Ollama test/test file",
    ):
        res = resolver.resolve_existing(variant, expected_kind="file")
        assert res.status == "resolved", f"Failed to resolve {variant}: {res}"
        assert res.resolved_path == target.resolve()

    # Exact AI failure pattern: "Downloads/Zetro Ollama test.txt" when "ZETRO_Ollama_Test" is a dir
    merged = resolver.resolve_existing(
        str(downloads / "Zetro Ollama test.txt"),
        expected_kind="file",
        hint_text="Change the content of the test file inside Zetro Ollama test inside Downloads",
    )
    assert merged.status == "resolved"
    assert merged.resolved_path == target.resolve()


def test_smart_resolver_ambiguity_missing_and_wrong_extension(tmp_path: Path) -> None:
    """Multiple fuzzy/nested matches must return ambiguous; missing files must never resolve."""
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    (downloads / "ZETRO_Build_Alpha").mkdir()
    (downloads / "ZETRO_Build_Beta").mkdir()
    (downloads / "ZETRO_Build_Alpha" / "notes.txt").write_text("a", encoding="utf-8")
    (downloads / "ZETRO_Build_Beta" / "notes.txt").write_text("b", encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL)
    resolver = SmartPathResolver(pm, user_folders_fn=lambda: {"Downloads": downloads})

    amb = resolver.resolve_existing(str(downloads / "Zetro Build" / "notes.txt"), expected_kind="file")
    assert amb.status == "ambiguous"
    assert amb.resolved_path is None
    assert len(amb.candidates) == 2

    missing = resolver.resolve_existing(str(downloads / "ZETRO_Build_Alpha" / "nonexistent.txt"), expected_kind="file")
    assert missing.status == "not_found"
    assert missing.resolved_path is None

    wrong_ext = resolver.resolve_existing(str(downloads / "ZETRO_Build_Alpha" / "notes.md"), expected_kind="file")
    assert wrong_ext.status == "not_found"


def test_edit_text_file_never_creates_missing_file_and_preserves_existing(tmp_path: Path) -> None:
    """edit_text_file refuses missing files; create_text_file(overwrite=False) preserves existing."""
    ws = tmp_path / "ws"
    ws.mkdir()
    existing = ws / "keep.txt"
    existing.write_text("original", encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    resolver = SmartPathResolver(pm)

    missing_edit = registry.execute(
        "edit_text_file",
        {"path": str(ws / "does_not_exist.txt"), "target_text": "x", "replacement_text": "oops"},
        pm,
        path_resolver=resolver,
    )
    assert missing_edit.success is False
    assert not (ws / "does_not_exist.txt").exists()

    no_overwrite = registry.execute(
        "create_text_file",
        {"path": str(existing), "content": "clobbered", "overwrite": False},
        pm,
        path_resolver=resolver,
    )
    assert no_overwrite.success is False
    assert existing.read_text(encoding="utf-8") == "original"


def test_filesystem_context_resolves_previous_references(tmp_path: Path) -> None:
    """FilesystemContext resolves 'the folder I created earlier' and 'the previous file'."""
    ws = tmp_path / "ws"
    ws.mkdir()
    sub = ws / "ZETRO_Ollama_Test"
    sub.mkdir()
    f = sub / "test.txt"
    f.write_text("v1", encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    ctx = FilesystemContext()
    ctx.record(sub, "dir", "created")
    ctx.record(f, "file", "edited")

    assert ctx.resolve_reference("the folder I created earlier", "dir", pm) == sub.resolve()
    assert ctx.resolve_reference("change the previous file again", "file", pm) == f.resolve()


def test_path_selection_dialog_select_and_cancel(qapp, tmp_path: Path) -> None:
    """PathSelectionDialog returns chosen candidate on accept and None on cancel."""
    c1 = str(tmp_path / "ZETRO_One" / "test.txt")
    c2 = str(tmp_path / "ZETRO_Two" / "test.txt")

    dlg = PathSelectionDialog("TSK-1", "Downloads/Zetro/test.txt", [c1, c2])
    dlg.candidates_list.setCurrentRow(1)
    dlg.select_button.click()
    assert dlg.result() == QDialog.DialogCode.Accepted
    assert dlg.selected_path == c2

    dlg2 = PathSelectionDialog("TSK-2", "Downloads/Zetro/test.txt", [c1, c2])
    dlg2.cancel_button.click()
    assert dlg2.result() == QDialog.DialogCode.Rejected
    assert dlg2.selected_path is None


def test_unified_gemini_and_ollama_edit_with_imperfect_path_and_disambiguation(tmp_path: Path) -> None:
    """Both Gemini and Ollama edit ZETRO_Ollama_Test/test.txt even when AI guesses Zetro Ollama test.txt."""
    downloads = tmp_path / "Downloads"
    downloads.mkdir()
    actual_dir = downloads / "ZETRO_Ollama_Test"
    actual_dir.mkdir()
    actual_file = actual_dir / "test.txt"

    pm = PermissionManager(allowed_dirs=(tmp_path / "other",), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    resolver = SmartPathResolver(pm, user_folders_fn=lambda: {"Home": tmp_path, "Downloads": downloads})

    updated_text = "Hey this is the updated test script"
    user_prompt = (
        "Change the content of the test file inside Zetro Ollama test inside Downloads. "
        f"Change the text to '{updated_text}'."
    )

    for provider_key in ("gemini", "ollama"):
        actual_file.write_text("old text", encoding="utf-8")
        turn = {"n": 0}

        class _MockAI:
            name = "local" if provider_key == "ollama" else "gemini"
            model = "qwen3:4b" if provider_key == "ollama" else "gemini-2.5-flash"

            def generate(self, messages):
                return self.generate_with_tools(messages)

            def generate_with_tools(self, messages, tools=None):
                turn["n"] += 1
                if turn["n"] == 1:
                    # Simulate AI guessing the wrong literal path with spaces & merged .txt!
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="overwrite_file",
                                arguments={
                                    "path": str(downloads / "Zetro Ollama test.txt"),
                                    "new_content": updated_text,
                                },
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
                                name="read_file",
                                arguments={"path": "the previous file"},
                            ),
                        ),
                    )
                return ProviderResponse(
                    content=json.dumps(
                        {
                            "action": "final_answer",
                            "answer": f"Updated and verified {actual_file}",
                        }
                    ),
                    model=self.model,
                    provider=self.name,
                )

        router = AIRouter(
            _make_settings(tmp_path, provider=provider_key),
            providers={provider_key: _MockAI()},
        )
        executor = TaskExecutor(
            router=router,
            task_manager=tm,
            tool_registry=registry,
            permission_manager=pm,
            path_resolver=resolver,
        )
        rec, _ = tm.create_task(user_prompt, source="text", provider=provider_key, model=_MockAI.model)
        outcome = executor.execute(rec.id, user_prompt)
        assert outcome.status == TaskStatus.COMPLETED
        assert actual_file.read_text(encoding="utf-8") == updated_text
        assert executor.fs_context.last_file is not None
        assert executor.fs_context.last_file.path == actual_file.resolve()
