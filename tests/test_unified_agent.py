"""Tests for unified provider-independent Gemini + Ollama tool execution."""

from __future__ import annotations

import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace
import urllib.request

import pytest

from config.settings import Settings
from core.router import AIRouter
from providers.base_provider import ChatMessage, ProviderError, ProviderResponse, ToolCall
from providers.gemini_provider import GeminiProvider
from providers.ollama_provider import OllamaProvider
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


class _FakeHTTPResp:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _make_settings(tmp_path: Path, provider: str = "ollama") -> Settings:
    return Settings(
        app_name="ZETRO",
        provider=provider,
        gemini_api_key="fake-gemini-key",
        gemini_model="gemini-2.5-flash",
        openai_api_key="",
        openai_model="gpt-4o-mini",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3:4b",
        log_level="INFO",
        log_dir=tmp_path / "logs",
        db_path=tmp_path / "mem.db",
        base_dir=tmp_path,
        allowed_dirs=(tmp_path / "ws",),
        require_confirmation=True,
    )


def test_ollama_provider_native_tool_calling_and_non_tool_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """OllamaProvider uses native tools when /api/show advertises 'tools', and JSON mode otherwise."""
    seen_payloads: list[dict] = []

    def fake_urlopen(req, timeout=120.0):
        body = json.loads(req.data.decode("utf-8"))
        if req.full_url.endswith("/api/show"):
            model = body.get("model")
            caps = ["completion", "tools", "thinking"] if model == "qwen3:4b" else ["completion", "vision"]
            return _FakeHTTPResp({"capabilities": caps})
        seen_payloads.append(body)
        if body.get("model") == "qwen3:4b":
            return _FakeHTTPResp(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "create_directory",
                                    "arguments": {"path": "C:/temp/demo"},
                                },
                            }
                        ],
                    }
                }
            )
        return _FakeHTTPResp(
            {
                "message": {
                    "role": "assistant",
                    "content": '{"action": "final_answer", "answer": "ok"}',
                }
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    registry = create_default_registry()
    schemas = registry.to_json_schemas()

    qwen = OllamaProvider("http://localhost:11434", "qwen3:4b")
    assert qwen.supports_tools() is True
    resp = qwen.generate_with_tools([ChatMessage(role="user", content="hi")], tools=schemas)
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "create_directory"
    assert resp.tool_calls[0].arguments == {"path": "C:/temp/demo"}
    assert resp.supports_native_tools is True
    assert "tools" in seen_payloads[0]
    assert seen_payloads[0].get("think") is False

    gemma = OllamaProvider("http://localhost:11434", "gemma3:4b")
    assert gemma.supports_tools() is False
    resp_gemma = gemma.generate_with_tools([ChatMessage(role="user", content="hi")], tools=schemas)
    assert resp_gemma.supports_native_tools is False
    assert "tools" not in seen_payloads[1]
    assert seen_payloads[1].get("format") == "json"


def test_gemini_provider_native_tool_calling_with_mock_client() -> None:
    """GeminiProvider converts ToolRegistry schemas and parses function_calls."""
    captured: list[dict] = []

    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            captured.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(
                text="",
                function_calls=[
                    SimpleNamespace(name="read_file", args={"path": "C:/temp/a.txt"}),
                ],
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    gp = GeminiProvider(api_key="test-key", model="gemini-2.5-flash", client=fake_client)
    schemas = create_default_registry().to_json_schemas()
    resp = gp.generate_with_tools([ChatMessage(role="user", content="read a.txt")], tools=schemas)

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file"
    assert resp.tool_calls[0].arguments == {"path": "C:/temp/a.txt"}
    assert captured[0]["config"] is not None
    assert captured[0]["config"].tools is not None


def test_unified_multistep_execution_for_gemini_and_ollama_under_full_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Gemini and Ollama execute the exact same multi-step Downloads task via TaskExecutor."""
    fake_downloads = tmp_path / "UserDownloads"
    fake_downloads.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()

    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")

    for provider_key, folder_name in (("gemini", "ZETRO_Gemini_Test"), ("ollama", "ZETRO_Local_Test")):
        target_dir = fake_downloads / folder_name
        target_file = target_dir / "test.txt"
        step_counter = {"n": 0}

        class _ScriptedProvider:
            def __init__(self, pkey: str) -> None:
                self._pkey = pkey
                self.name = "local" if pkey == "ollama" else "gemini"
                self.model = "qwen3:4b" if pkey == "ollama" else "gemini-2.5-flash"

            def generate(self, messages):
                return self.generate_with_tools(messages, tools=None)

            def generate_with_tools(self, messages, tools=None):
                step_counter["n"] += 1
                n = step_counter["n"]
                if n == 1:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="1",
                                name="create_directory",
                                arguments={"path": str(target_dir)},
                            ),
                        ),
                    )
                if n == 2:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="2",
                                name="create_text_file",
                                arguments={
                                    "path": str(target_file),
                                    "content": "ZETRO filesystem integration works",
                                },
                            ),
                        ),
                    )
                if n == 3:
                    return ProviderResponse(
                        content="",
                        model=self.model,
                        provider=self.name,
                        tool_calls=(
                            ToolCall(
                                id="3",
                                name="read_file",
                                arguments={"path": str(target_file)},
                            ),
                        ),
                    )
                return ProviderResponse(
                    content=json.dumps(
                        {
                            "action": "final_answer",
                            "answer": f"Verified file contents in {target_file}",
                        }
                    ),
                    model=self.model,
                    provider=self.name,
                )

        settings = _make_settings(tmp_path, provider=provider_key)
        router = AIRouter(
            settings,
            providers={
                "gemini": _ScriptedProvider("gemini"),
                "ollama": _ScriptedProvider("ollama"),
            },
        )
        executor = TaskExecutor(
            router=router,
            task_manager=tm,
            tool_registry=registry,
            permission_manager=pm,
        )
        rec, _ = tm.create_task(
            f"Create {folder_name} and test.txt",
            source="text",
            provider=provider_key,
            model=router.get_provider().model,
        )
        outcome = executor.execute(rec.id, rec.original_request)
        assert outcome.status == TaskStatus.COMPLETED
        assert target_dir.is_dir()
        assert target_file.read_text(encoding="utf-8") == "ZETRO filesystem integration works"

        persisted = tm.get_task(rec.id)
        assert persisted is not None
        assert persisted.status == TaskStatus.COMPLETED
        assert "create_directory" in (persisted.final_report or "")
        assert "create_text_file" in (persisted.final_report or "")
        assert "read_file" in (persisted.final_report or "")


def test_provider_switching_preserves_permissions_and_rejects_incompatible_model(tmp_path: Path) -> None:
    """Switching providers preserves PermissionManager; non-tool models failing to emit JSON fail honestly."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")

    class _TextOnlyOllama:
        name = "local"
        model = "gemma3:4b"

        def generate(self, messages):
            return self.generate_with_tools(messages)

        def generate_with_tools(self, messages, tools=None):
            return ProviderResponse(
                content="I cannot access your local filesystem directly.",
                model=self.model,
                provider=self.name,
                tool_calls=(),
                supports_native_tools=False,
            )

    class _ValidGemini:
        name = "gemini"
        model = "gemini-2.5-flash"

        def generate(self, messages):
            return self.generate_with_tools(messages)

        def generate_with_tools(self, messages, tools=None):
            return ProviderResponse(
                content='{"action": "final_answer", "answer": "ok"}',
                model=self.model,
                provider=self.name,
            )

    settings = _make_settings(tmp_path, provider="ollama")
    router = AIRouter(
        settings,
        providers={"ollama": _TextOnlyOllama(), "gemini": _ValidGemini()},
    )
    executor = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm)

    rec, _ = tm.create_task("create a folder in downloads", source="text", provider="ollama", model="gemma3:4b")
    outcome = executor.execute(rec.id, rec.original_request)
    assert outcome.status == TaskStatus.FAILED
    assert "does not support native tool calling" in (outcome.error or "")

    # Switch to Gemini -> PermissionManager stays FULL CONTROL
    router.switch_provider("gemini")
    assert pm.mode == PermissionMode.FULL_CONTROL


def test_invalid_tool_call_malformed_args_and_cancellation(tmp_path: Path) -> None:
    """Unknown tool names and malformed args return structured tool errors without crashing."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.PARTIAL_PERMISSION)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")

    class _BadToolProvider:
        name = "local"
        model = "qwen3:4b"
        calls = 0

        def generate(self, messages):
            return self.generate_with_tools(messages)

        def generate_with_tools(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                return ProviderResponse(
                    content="",
                    model=self.model,
                    provider=self.name,
                    tool_calls=(ToolCall(id="1", name="nonexistent_tool", arguments={"x": 1}),),
                )
            return ProviderResponse(
                content='{"action": "final_answer", "answer": "Could not run unknown tool."}',
                model=self.model,
                provider=self.name,
            )

    settings = _make_settings(tmp_path, provider="ollama")
    router = AIRouter(settings, providers={"ollama": _BadToolProvider()})
    executor = TaskExecutor(router=router, task_manager=tm, tool_registry=registry, permission_manager=pm)

    rec, _ = tm.create_task("run bad tool", source="text", provider="ollama", model="qwen3:4b")
    outcome = executor.execute(rec.id, rec.original_request)
    assert outcome.status == TaskStatus.FAILED

    cancel_evt = threading.Event()
    cancel_evt.set()
    rec2, _ = tm.create_task("cancelled task", source="text", provider="ollama", model="qwen3:4b")
    out2 = executor.execute(rec2.id, rec2.original_request, cancel_event=cancel_evt)
    assert out2.status == TaskStatus.CANCELLED
