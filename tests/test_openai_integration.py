"""Phase 16 OpenAI provider integration tests (auth, chat, memory, tools, routing, errors)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import openai
import pytest

from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import ConnectionStatus, verify_openai
from core.router import AIRouter
from memory.manager import MemoryManager
from providers.base_provider import ChatMessage, ProviderError, ProviderResponse
from providers.openai_provider import OpenAIProvider
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry


def _make_settings(tmp_path: Path, provider: str = "openai") -> Settings:
    return Settings(
        app_name="ZETRO",
        provider=provider,
        gemini_api_key="fake-gemini",
        gemini_model="gemini-3.5-flash-lite",
        openai_api_key="sk-test-1234567890abcdef",
        openai_model="gpt-5.5",
        ollama_base_url="http://localhost:11434",
        ollama_model="qwen3:4b",
        log_level="INFO",
        log_dir=tmp_path / "logs",
        db_path=tmp_path / "mem.db",
        base_dir=tmp_path,
        allowed_dirs=(tmp_path,),
        require_confirmation=True,
    )


def test_openai_error_handling_and_key_redaction() -> None:
    """OpenAIProvider classifies auth, model-not-found, quota, network, and redacts sk- keys."""
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    mock_client = MagicMock()
    op = OpenAIProvider(api_key="sk-secret-key-123456789", model="gpt-5.5", client=mock_client)

    mock_client.responses.create.side_effect = openai.AuthenticationError(
        "Invalid key sk-secret-key-123456789",
        response=httpx2.Response(401, request=req),
        body=None,
    )
    with pytest.raises(ProviderError, match="authentication failed") as exc_auth:
        op.test_connection()
    assert "sk-secret-key" not in str(exc_auth.value)

    mock_client.responses.create.side_effect = openai.NotFoundError(
        "Model not found",
        response=httpx2.Response(404, request=req),
        body=None,
    )
    with pytest.raises(ProviderError, match="unavailable or not found"):
        op.test_connection()

    mock_client.responses.create.side_effect = openai.RateLimitError(
        "You exceeded your current quota, please check billing.",
        response=httpx2.Response(429, request=req),
        body=None,
    )
    with pytest.raises(ProviderError, match="quota exceeded"):
        op.test_connection()

    mock_client.responses.create.side_effect = openai.APIConnectionError(request=req)
    with pytest.raises(ProviderError, match="Network error"):
        op.test_connection()


def test_openai_qa_multiturn_memory_and_provider_switching(tmp_path: Path) -> None:
    """Verify simple Q&A, multi-turn history, memory injection, and switching OpenAI/Gemini/Ollama."""
    seen_calls: list[dict] = []

    class _FakeResponses:
        def create(self, **kwargs):
            seen_calls.append(kwargs)
            return SimpleNamespace(output_text="OpenAI OK", output=[])

    op = OpenAIProvider(
        api_key="sk-valid-key-123456789",
        model="gpt-5.5",
        client=SimpleNamespace(responses=_FakeResponses()),
    )
    gemini_stub = SimpleNamespace(
        name="gemini",
        model="gemini-3.5-flash-lite",
        generate=lambda msgs: ProviderResponse(content="Gemini OK", model="gemini-3.5-flash-lite", provider="gemini"),
    )
    ollama_stub = SimpleNamespace(
        name="local",
        model="qwen3:4b",
        generate=lambda msgs: ProviderResponse(content="Ollama OK", model="qwen3:4b", provider="local"),
    )

    settings = _make_settings(tmp_path, provider="openai")
    router = AIRouter(
        settings,
        providers={"openai": op, "gemini": gemini_stub, "ollama": ollama_stub},
        internet_check_fn=lambda: True,
    )
    mem = MemoryManager(db_path=tmp_path / "mem.db")
    mem.save_memory("User prefers concise engineering answers.", category="preference")

    brain = ZetroBrain(router, memory_manager=mem)
    r1 = brain.ask("Hello ZETRO")
    assert r1.content == "OpenAI OK"
    assert "User prefers concise engineering answers." in (seen_calls[0].get("instructions") or "")

    r2 = brain.ask("Follow up question")
    assert r2.content == "OpenAI OK"
    assert len(seen_calls[1]["input"]) >= 3  # user1, assistant1, user2

    # Switch to Gemini and Ollama cleanly
    brain.switch_provider("gemini")
    assert brain.ask("Ping").content == "Gemini OK"
    brain.switch_provider("ollama")
    assert brain.ask("Ping").content == "Ollama OK"


def test_openai_tool_calling_and_permission_enforcement(tmp_path: Path) -> None:
    """OpenAI uses universal ToolRegistry and shared PermissionManager."""
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "oai.txt"

    class _ToolResponses:
        def __init__(self) -> None:
            self.n = 0

        def create(self, **kwargs):
            self.n += 1
            if self.n == 1:
                return SimpleNamespace(
                    output_text="",
                    output=[
                        SimpleNamespace(
                            type="function_call",
                            call_id="c1",
                            name="create_text_file",
                            arguments=json.dumps({"path": str(target), "content": "via OpenAI"}),
                        )
                    ],
                )
            return SimpleNamespace(output_text='{"action":"final_answer","answer":"Created."}', output=[])

    op = OpenAIProvider(
        api_key="sk-valid-key-123456789",
        model="gpt-5.5",
        client=SimpleNamespace(responses=_ToolResponses()),
    )
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    router = AIRouter(_make_settings(tmp_path, provider="openai"), providers={"openai": op})
    ex = TaskExecutor(
        router=router,
        task_manager=tm,
        tool_registry=registry,
        permission_manager=pm,
        path_resolver=SmartPathResolver(pm),
    )
    rec, _ = tm.create_task("Create oai.txt", source="text", provider="openai", model="gpt-5.5")
    out = ex.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED
    assert target.read_text(encoding="utf-8") == "via OpenAI"


def test_verify_openai_probes_generation_and_handles_quota() -> None:
    """verify_openai performs a real minimal generation check and reports QUOTA_EXCEEDED."""
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    quota_client = MagicMock()
    quota_client.models.retrieve.return_value = MagicMock()
    quota_client.responses.create.side_effect = openai.RateLimitError(
        "No credits remaining",
        response=httpx2.Response(429, request=req),
        body=None,
    )
    st = verify_openai("sk-test-key-123", "gpt-5.5", client=quota_client)
    assert st.status == ConnectionStatus.QUOTA_EXCEEDED
