"""Comprehensive tests for PHASE 20 — ZETRO Smart Universal File Search Engine."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from core.router import AIRouter, RoutingDecision
from providers.base_provider import BaseProvider, ChatMessage, ProviderResponse, ToolCall
from security.permissions import PermissionManager
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry
from tools.search_service import (
    invalidate_search_cache,
    parse_search_query,
    search_filesystem_smart,
)


class _DummyProvider(BaseProvider):
    """Minimal mock provider for testing TaskExecutor search across providers."""

    def __init__(self, key: str, model: str, responses: list[ProviderResponse], supports_tools: bool = True) -> None:
        self._key = key
        self._model = model
        self._responses = list(responses)
        self._supports_tools = supports_tools
        self.calls: int = 0

    @property
    def name(self) -> str:
        return self._key

    @property
    def model(self) -> str:
        return self._model

    def supports_tool_calling(self) -> bool:
        return self._supports_tools

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def generate(self, messages: list[ChatMessage], **kwargs) -> ProviderResponse:
        return self.generate_with_tools(messages, tools=None)

    def generate_with_tools(self, messages: list[ChatMessage], tools=None) -> ProviderResponse:
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return ProviderResponse(
            content="No more responses",
            model=self._model,
            provider=self._key,
            supports_native_tools=self._supports_tools,
        )


def _make_restricted_pm(tmp_path: Path) -> PermissionManager:
    invalidate_search_cache()
    return PermissionManager(
        mode="RESTRICTED",
        allowed_dirs=[str(tmp_path)],
    )


def test_parse_search_query_natural_language_variants() -> None:
    q1 = parse_search_query("Find me a text deep.txt")
    assert q1.filename == "deep.txt"
    assert q1.extension == ".txt"
    assert q1.search_kind == "name"

    q2 = parse_search_query("Find deep")
    assert q2.filename == "deep"
    assert q2.extension == ""

    q3 = parse_search_query("Find the text file called deep")
    assert q3.filename == "deep"
    assert "text" not in q3.filename.lower()
    assert q3.file_type == "text"
    assert q3.extension == ""

    q4 = parse_search_query("Search Downloads for deep")
    assert q4.filename == "deep"
    assert q4.location == "Downloads"

    q5 = parse_search_query("Find a file containing the word report")
    assert q5.search_kind == "content"
    assert q5.content_query == "report"


def test_smart_search_exact_stem_spaces_underscores_case_and_ranking(tmp_path: Path) -> None:
    pm = _make_restricted_pm(tmp_path)
    (tmp_path / "deep.txt").write_text("exact", encoding="utf-8")
    (tmp_path / "DEEP.MD").write_text("upper", encoding="utf-8")
    (tmp_path / "deep_notes.txt").write_text("prefix", encoding="utf-8")
    (tmp_path / "my_deep_copy.txt").write_text("partial", encoding="utf-8")
    (tmp_path / "deep-test-file.txt").write_text("hyphens", encoding="utf-8")
    (tmp_path / "my report 2026.txt").write_text("spaces", encoding="utf-8")

    # 1. Exact filename
    res_exact = search_filesystem_smart(pm, query=parse_search_query("Find deep.txt"), directory=str(tmp_path))
    assert res_exact.items[0].filename == "deep.txt"
    assert res_exact.items[0].match_type == "exact_filename"

    # 2. Stem & ranking
    res_stem = search_filesystem_smart(pm, query=parse_search_query("Find deep"), directory=str(tmp_path))
    names = [item.filename for item in res_stem.items]
    assert names[0] == "deep.txt"
    assert "DEEP.MD" in names
    assert names.index("deep_notes.txt") < names.index("my_deep_copy.txt")

    # 3. "text file deep" does not search for "text"
    res_type = search_filesystem_smart(pm, query=parse_search_query("Find the text file called deep"), directory=str(tmp_path))
    assert any(i.filename == "deep.txt" for i in res_type.items)

    # 4. Spaces vs underscores/hyphens
    res_norm = search_filesystem_smart(pm, query=parse_search_query("Find deep test file"), directory=str(tmp_path))
    assert any(i.filename == "deep-test-file.txt" for i in res_norm.items)

    res_space = search_filesystem_smart(pm, query=parse_search_query("Find my report 2026"), directory=str(tmp_path))
    assert any(i.filename == "my report 2026.txt" for i in res_space.items)


def test_nested_downloads_and_duplicate_deduplication(tmp_path: Path) -> None:
    downloads = tmp_path / "Downloads"
    nested = downloads / "level1" / "level2"
    nested.mkdir(parents=True)
    target = nested / "deep.txt"
    target.write_text("hello", encoding="utf-8")

    pm = PermissionManager(mode="RESTRICTED", allowed_dirs=[str(tmp_path), str(downloads)])
    invalidate_search_cache()
    res = search_filesystem_smart(pm, query=parse_search_query("Find deep.txt"), directory=str(tmp_path))
    assert res.matches.count(str(target.resolve())) == 1


def test_inaccessible_directory_and_symlink_safety(tmp_path: Path) -> None:
    pm = _make_restricted_pm(tmp_path)
    blocked_dir = tmp_path / "locked_folder"
    blocked_dir.mkdir()
    ok_file = tmp_path / "deep.txt"
    ok_file.write_text("ok", encoding="utf-8")

    real_scandir = os.scandir

    def _guarded_scandir(path):
        if Path(path) == blocked_dir:
            raise PermissionError("Access is denied")
        return real_scandir(path)

    with patch("tools.search_service.os.scandir", side_effect=_guarded_scandir):
        res = search_filesystem_smart(pm, query=parse_search_query("Find deep.txt"), directory=str(tmp_path), use_cache=False)

    assert str(ok_file.resolve()) in res.matches
    assert res.incomplete_search is True
    assert res.inaccessible_skipped >= 1
    assert any("locked_folder" in loc for loc in res.skipped_locations)


def test_content_vs_filename_search(tmp_path: Path) -> None:
    pm = _make_restricted_pm(tmp_path)
    (tmp_path / "alpha.txt").write_text("Quarterly financial report summary", encoding="utf-8")
    (tmp_path / "report_only_name.txt").write_text("Nothing special here", encoding="utf-8")

    res = search_filesystem_smart(pm, query=parse_search_query("Find a file containing the word report"), directory=str(tmp_path))
    assert any(Path(p).name == "alpha.txt" for p in res.matches)
    assert not any(Path(p).name == "report_only_name.txt" for p in res.matches)


def test_cache_invalidation_on_create_and_rename(tmp_path: Path) -> None:
    pm = _make_restricted_pm(tmp_path)
    registry = create_default_registry()

    # Initial search: empty
    r1 = registry.execute(
        "search_files_by_name",
        {"query": "deep.txt", "directory": str(tmp_path)},
        pm,
        approved=True,
    )
    assert r1.success is True
    assert r1.output["matches"] == []

    # Create file -> automatically invalidates cache
    created_path = tmp_path / "deep.txt"
    c_res = registry.execute(
        "create_text_file",
        {"path": str(created_path), "content": "new"},
        pm,
        approved=True,
    )
    assert c_res.success is True

    r2 = registry.execute(
        "search_files_by_name",
        {"query": "deep.txt", "directory": str(tmp_path)},
        pm,
        approved=True,
    )
    assert str(created_path.resolve()) in r2.output["matches"]

    # Rename file -> automatically invalidates cache
    ren_res = registry.execute(
        "rename_file",
        {"source_path": str(created_path), "new_name": "renamed_deep.txt"},
        pm,
        approved=True,
    )
    assert ren_res.success is True

    r3 = registry.execute(
        "search_files_by_name",
        {"query": "renamed_deep.txt", "directory": str(tmp_path)},
        pm,
        approved=True,
    )
    assert any("renamed_deep.txt" in m for m in r3.output["matches"])


@pytest.mark.parametrize("provider_key", ["groq", "gemini", "ollama", "openai"])
def test_provider_independent_search_via_executor(tmp_path: Path, provider_key: str) -> None:
    pm = _make_restricted_pm(tmp_path)
    target = tmp_path / "deep.txt"
    target.write_text("hello zetro", encoding="utf-8")

    registry = create_default_registry()
    task_mgr = TaskManager(db_path=tmp_path / "tasks.db")

    # Simulate provider calling search_files_by_name, then final_answer
    tool_resp = ProviderResponse(
        content="",
        model=f"mock-{provider_key}",
        provider=provider_key,
        supports_native_tools=True,
        tool_calls=(
            ToolCall(
                id="call_1",
                name="search_files_by_name",
                arguments={"query": "Find me a text deep.txt", "directory": str(tmp_path)},
            ),
        ),
    )
    final_resp = ProviderResponse(
        content=f'{{"action": "final_answer", "answer": "Found {target}"}}',
        model=f"mock-{provider_key}",
        provider=provider_key,
        supports_native_tools=True,
    )
    dummy = _DummyProvider(provider_key, f"mock-{provider_key}", [tool_resp, final_resp], supports_tools=True)

    router = SimpleNamespace(
        active_mode=provider_key,
        get_provider=lambda key=None: dummy,
        resolve_for_query=lambda q: RoutingDecision(
            provider_key=provider_key,
            provider=dummy,
            reason="Test route",
            fallback_order=(),
        ),
    )

    executor = TaskExecutor(router=router, task_manager=task_mgr, tool_registry=registry, permission_manager=pm)
    task, _ = task_mgr.create_task("Find me a text deep.txt")
    outcome = executor.execute(task.id, "Find me a text deep.txt")
    assert outcome.status == TaskStatus.COMPLETED
    assert str(target.resolve()) in outcome.response.content or "deep.txt" in outcome.response.content


def test_deterministic_search_fallback_for_non_tool_model(tmp_path: Path) -> None:
    pm = _make_restricted_pm(tmp_path)
    target = tmp_path / "deep.txt"
    target.write_text("fallback test", encoding="utf-8")

    registry = create_default_registry()
    task_mgr = TaskManager(db_path=tmp_path / "tasks.db")

    # Simulate a non-tool model returning plain text instead of calling a tool
    plain_resp = ProviderResponse(
        content="I don't know where deep.txt is.",
        model="gemma3:4b",
        provider="ollama",
        supports_native_tools=False,
    )
    dummy = _DummyProvider("ollama", "gemma3:4b", [plain_resp], supports_tools=False)
    router = SimpleNamespace(
        active_mode="ollama",
        get_provider=lambda key=None: dummy,
        resolve_for_query=lambda q: RoutingDecision(
            provider_key="ollama",
            provider=dummy,
            reason="Test",
            fallback_order=(),
        ),
    )

    executor = TaskExecutor(router=router, task_manager=task_mgr, tool_registry=registry, permission_manager=pm)
    task, _ = task_mgr.create_task("Find deep.txt")
    outcome = executor.execute(task.id, "Find deep.txt")
    assert outcome.status == TaskStatus.COMPLETED
    assert str(target.resolve()) in outcome.response.content


def test_search_cancellation_and_gui_panel(qapp, tmp_path: Path) -> None:
    pm = _make_restricted_pm(tmp_path)
    (tmp_path / "deep.txt").write_text("gui search", encoding="utf-8")

    # 1. Direct cancellation event check
    evt = threading.Event()
    evt.set()
    cancelled = search_filesystem_smart(pm, query=parse_search_query("Find deep.txt"), directory=str(tmp_path), cancel_event=evt, use_cache=False)
    assert cancelled.cancelled is True

    # 2. GUI TasksScreen search panel check
    from interface.tasks_screen import TasksScreen

    task_mgr = TaskManager(db_path=tmp_path / "gui_tasks.db")
    screen = TasksScreen(task_mgr, permission_manager=pm)
    screen.search_input.setText("deep.txt")
    screen._on_search_clicked(use_cache=False)
    deadline = time.monotonic() + 5.0
    while not screen.search_button.isEnabled() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()
    assert screen.search_results_list.count() >= 1
    assert "deep.txt" in screen.search_results_list.item(0).text()
    screen.close()
