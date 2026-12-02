"""Unit tests for AIRouter, ZetroBrain, and provider switching."""

from __future__ import annotations

from typing import Sequence

import pytest

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class _StubProvider(BaseProvider):
    """In-memory stub provider for deterministic router and brain tests."""

    def __init__(self, name: str, model: str, reply: str = "ok", should_fail: bool = False) -> None:
        self._name = name
        self._model = model
        self._reply = reply
        self._should_fail = should_fail
        self.calls: list[list[ChatMessage]] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        self.calls.append(list(messages))
        if self._should_fail:
            raise ProviderError(f"{self._name} failed intentionally")
        return ProviderResponse(content=self._reply, model=self._model, provider=self._name)


def _make_stub_map() -> dict[str, _StubProvider]:
    return {
        "gemini": _StubProvider("gemini", "gemini-2.5-flash", reply="Gemini reply"),
        "openai": _StubProvider("cloud", "gpt-4o-mini", reply="OpenAI reply"),
        "ollama": _StubProvider("local", "llama3.2", reply="Ollama reply"),
    }


def test_router_selects_configured_provider() -> None:
    """Verify AIRouter selects 'gemini', 'openai', 'ollama' and legacy aliases."""
    stubs = _make_stub_map()

    for mode in ("gemini", "openai", "ollama"):
        router = AIRouter(Settings(provider=mode), providers=stubs)
        assert router.active_mode == mode
        assert router.get_provider() is stubs[mode]

    # Legacy Phase 2 aliases still resolve cleanly
    assert AIRouter(Settings(provider="local"), providers=stubs).active_mode == "ollama"
    assert AIRouter(Settings(provider="cloud"), providers=stubs).active_mode == "openai"


def test_router_rejects_invalid_provider() -> None:
    """Verify AIRouter raises ProviderError for an invalid provider mode."""
    with pytest.raises(ProviderError, match="Invalid provider"):
        AIRouter(Settings(provider="invalid-mode"))


def test_brain_maintains_conversation_history_and_switches() -> None:
    """Verify ZetroBrain keeps session history across ollama -> gemini -> openai."""
    stubs = _make_stub_map()
    router = AIRouter(Settings(provider="ollama"), providers=stubs)
    brain = ZetroBrain(router, system_prompt="System prompt")

    r1 = brain.ask("First question")
    assert r1.content == "Ollama reply"

    switch_gemini = brain.switch_provider("gemini")
    assert "gemini" in switch_gemini
    r2 = brain.ask("Second question")
    assert r2.content == "Gemini reply"

    switch_openai = brain.switch_provider("openai")
    assert "gpt-4o-mini" in switch_openai
    r3 = brain.ask("Third question")
    assert r3.content == "OpenAI reply"

    # System + 3 user turns + 3 assistant turns = 7 messages
    assert len(brain.history) == 7
    assert [m.role for m in brain.history] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    # Gemini received prior Ollama turn; OpenAI received both prior turns
    assert len(stubs["gemini"].calls[0]) == 4
    assert len(stubs["openai"].calls[0]) == 6


def test_brain_rolls_back_user_turn_on_provider_error() -> None:
    """Verify failed provider calls do not leave dangling user turns in history."""
    failing_stub = _StubProvider("gemini", "gemini-2.5-flash", should_fail=True)
    stubs = _make_stub_map()
    stubs["gemini"] = failing_stub
    router = AIRouter(Settings(provider="gemini"), providers=stubs)
    brain = ZetroBrain(router, system_prompt="System")

    with pytest.raises(ProviderError, match="failed intentionally"):
        brain.ask("Will fail")

    assert len(brain.history) == 1
    assert brain.history[0].role == "system"
