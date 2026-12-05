"""Universal Tool Access tests across Gemini, Ollama, OpenAI, and all permission modes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import pytest

from config.settings import Settings
from core.capabilities import inspect_provider_capabilities
from core.router import AIRouter
from providers.base_provider import ChatMessage, ProviderResponse, ToolCall
from providers.openai_provider import OpenAIProvider
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


def _make_settings(tmp_path: Path, provider: str = "gemini") -> Settings:
    return Settings(
        app_name="ZETRO",
        provider=provider,
        gemini_api_key="fake-gemini",
        gemini_model="gemini-3.5-flash-lite",
        openai_api_key="fake-openai",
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


def test_openai_provider_native_tool_calling_with_mock_client() -> None:
    """OpenAIProvider translates ToolRegistry schemas and normalizes function_call items."""
    seen_kwargs: list[dict] = []

    class _FakeResponses:
        def create(self, **kwargs):
            seen_kwargs.append(kwargs)
            return SimpleNamespace(
                output_text="",
                output=[
                    SimpleNamespace(
                        type="function_call",
                        call_id="call_oai_1",
                        name="rename_file",
                        arguments='{"source_path": "a.txt", "new_name": "b.txt"}',
                    )
                ],
            )

    client = SimpleNamespace(responses=_FakeResponses())
    op = OpenAIProvider(api_key="sk-test", model="gpt-4o-mini", client=client)
    schemas = create_default_registry().to_json_schemas()

    resp = op.generate_with_tools([ChatMessage(role="user", content="Rename a.txt")], tools=schemas)
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "rename_file"
    assert resp.tool_calls[0].arguments == {"source_path": "a.txt", "new_name": "b.txt"}
    assert len(seen_kwargs[0]["tools"]) == len(schemas)


def test_capability_inspector_reports_all_tools_and_model_support(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """inspect_provider_capabilities reports registered, exposed, model-supported, and gated tools."""
    def fake_urlopen(req, timeout=120.0):
        body = json.loads(req.data.decode("utf-8"))
        caps = ["completion", "tools", "thinking"] if body.get("model") == "qwen3:4b" else ["completion", "vision"]
        data = json.dumps({"capabilities": caps}).encode("utf-8")

        class _R:
            def read(self):
                return data
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False

        return _R()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    registry = create_default_registry()
    ws = tmp_path / "ws"
    ws.mkdir()

    pm_full = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    router_qwen = AIRouter(_make_settings(tmp_path, provider="ollama"))
    rep_qwen = inspect_provider_capabilities(router_qwen, registry, pm_full)
    assert rep_qwen.native_tool_calling is True
    assert rep_qwen.exposed_tools == rep_qwen.registered_tools
    assert rep_qwen.blocked_or_gated_tools == ()

    s_gemma = _make_settings(tmp_path, provider="ollama")
    from dataclasses import replace
    router_gemma = AIRouter(replace(s_gemma, ollama_model="gemma3:4b"))
    rep_gemma = inspect_provider_capabilities(router_gemma, registry, pm_full)
    assert rep_gemma.native_tool_calling is False
    assert rep_gemma.model_supported_tools == ()

    pm_ask = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.ASK_EVERY_TIME)
    router_gemini = AIRouter(_make_settings(tmp_path, provider="gemini"))
    rep_ask = inspect_provider_capabilities(router_gemini, registry, pm_ask)
    assert "rename_file" in rep_ask.blocked_or_gated_tools
    assert "overwrite_file" in rep_ask.blocked_or_gated_tools


def test_universal_tests_a_through_e_for_gemini_ollama_and_openai(tmp_path: Path) -> None:
    """Run Tests A-E using the exact same ToolRegistry and PermissionManager across all 3 providers."""
    registry = create_default_registry()
    all_tool_names = {s.name for s in registry.list_specs()}
    tm = TaskManager(db_path=tmp_path / "tasks.db")

    for provider_key in ("gemini", "ollama", "openai"):
        root = tmp_path / provider_key
        downloads = root / "Downloads"
        documents = root / "Documents"
        downloads.mkdir(parents=True)
        documents.mkdir(parents=True)

        pm = PermissionManager(allowed_dirs=(root / "other",), mode=PermissionMode.FULL_CONTROL)
        resolver = SmartPathResolver(
            pm,
            user_folders_fn=lambda d=downloads, doc=documents, h=root: {
                "Home": h,
                "Downloads": d,
                "Documents": doc,
            },
        )

        # Seed zetro_success.txt in Downloads for Test A
        seed = downloads / "zetro_success.txt"
        seed.write_text("initial", encoding="utf-8")

        exposed_sets: list[set[str]] = []

        class _UniversalAI:
            name = "local" if provider_key == "ollama" else ("cloud" if provider_key == "openai" else "gemini")
            model = "qwen3:4b" if provider_key == "ollama" else ("gpt-4o-mini" if provider_key == "openai" else "gemini-3.5-flash-lite")

            def __init__(self, script) -> None:
                self._script = script
                self._idx = 0

            def generate(self, messages):
                return self.generate_with_tools(messages)

            def generate_with_tools(self, messages, tools=None):
                if tools is not None:
                    exposed_sets.append({t["function"]["name"] for t in tools})
                if self._idx < len(self._script):
                    tc = self._script[self._idx]
                    self._idx += 1
                    return ProviderResponse(content="", model=self.model, provider=self.name, tool_calls=(tc,))
                return ProviderResponse(
                    content=json.dumps({"action": "final_answer", "answer": "All verified."}),
                    model=self.model,
                    provider=self.name,
                )

        def run_scripted(prompt: str, script: list[ToolCall]) -> str:
            ai = _UniversalAI(script)
            router = AIRouter(_make_settings(tmp_path, provider=provider_key), providers={provider_key: ai})
            ex = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm, path_resolver=resolver, max_steps=7)
            rec, _ = tm.create_task(prompt, source="text", provider=provider_key, model=ai.model)
            return ex.execute(rec.id, prompt).status

        # Test A — Rename zetro_success.txt to resume.txt
        assert run_scripted(
            "Rename zetro_success.txt to resume.txt.",
            [ToolCall(id="1", name="rename_file", arguments={"source_path": str(seed), "new_name": "resume.txt"})],
        ) == TaskStatus.COMPLETED
        resume = downloads / "resume.txt"
        assert resume.is_file() and not seed.exists()

        # Test B — Edit resume.txt
        assert run_scripted(
            "Change the contents of resume.txt to ZETRO FULL CONTROL TEST.",
            [ToolCall(id="1", name="overwrite_file", arguments={"path": str(resume), "new_content": "ZETRO FULL CONTROL TEST"})],
        ) == TaskStatus.COMPLETED
        assert resume.read_text(encoding="utf-8") == "ZETRO FULL CONTROL TEST"

        # Test C — Copy resume.txt into Documents
        assert run_scripted(
            "Copy resume.txt into Documents.",
            [ToolCall(id="1", name="copy_file", arguments={"source_path": str(resume), "destination_directory": str(documents)})],
        ) == TaskStatus.COMPLETED
        assert (documents / "resume.txt").read_text(encoding="utf-8") == "ZETRO FULL CONTROL TEST"

        # Test D — Create folder ZETRO_TEST in Downloads
        test_folder = downloads / "ZETRO_TEST"
        assert run_scripted(
            "Create a folder named ZETRO_TEST in Downloads.",
            [ToolCall(id="1", name="create_directory", arguments={"path": str(test_folder)})],
        ) == TaskStatus.COMPLETED
        assert test_folder.is_dir()

        # Test E — Multi-step: create, write, rename, copy, verify both
        step_file = downloads / "draft.txt"
        renamed_file = downloads / "final_note.txt"
        assert run_scripted(
            "Create a text file, write content, rename it, copy it into Documents and verify both files.",
            [
                ToolCall(id="1", name="create_text_file", arguments={"path": str(step_file), "content": "multi-step body"}),
                ToolCall(id="2", name="rename_file", arguments={"source_path": str(step_file), "new_name": "final_note.txt"}),
                ToolCall(id="3", name="copy_file", arguments={"source_path": str(renamed_file), "destination_directory": str(documents)}),
                ToolCall(id="4", name="read_file", arguments={"path": str(renamed_file)}),
                ToolCall(id="5", name="read_file", arguments={"path": str(documents / "final_note.txt")}),
            ],
        ) == TaskStatus.COMPLETED
        assert renamed_file.read_text(encoding="utf-8") == "multi-step body"
        assert (documents / "final_note.txt").read_text(encoding="utf-8") == "multi-step body"

        # Verify ALL registered tools were exposed in FULL CONTROL for every provider
        assert all(s == all_tool_names for s in exposed_sets)


def test_ask_every_time_and_partial_permission_still_enforce_restrictions(tmp_path: Path) -> None:
    """ASK EVERY TIME and PARTIAL PERMISSION still gate operations even with universal ToolRegistry."""
    ws = tmp_path / "ws"
    ws.mkdir()
    f = ws / "a.txt"
    f.write_text("hello", encoding="utf-8")
    registry = create_default_registry()

    pm_ask = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.ASK_EVERY_TIME)
    r_ask = registry.execute("read_file", {"path": str(f)}, pm_ask, approved=False)
    assert r_ask.success is False
    assert "approval required" in (r_ask.error or "").lower()

    pm_partial = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.PARTIAL_PERMISSION)
    r_partial_read = registry.execute("read_file", {"path": str(f)}, pm_partial, approved=False)
    assert r_partial_read.success is True
    r_partial_over = registry.execute("overwrite_file", {"path": str(f), "new_content": "x"}, pm_partial, approved=False)
    assert r_partial_over.success is False
    assert "approval required" in (r_partial_over.error or "").lower()
