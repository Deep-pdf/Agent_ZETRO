"""Unit tests for AIRouter, ZetroBrain, and terminal chat commands."""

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


def test_router_selects_configured_provider() -> None:
    """Verify AIRouter selects 'local' or 'cloud' based on settings."""
    local_stub = _StubProvider("local", "llama3.2")
    cloud_stub = _StubProvider("cloud", "gpt-4o-mini")

    router_local = AIRouter(
        Settings(provider="local"),
        providers={"local": local_stub, "cloud": cloud_stub},
    )
    assert router_local.active_mode == "local"
    assert router_local.get_provider() is local_stub

    router_cloud = AIRouter(
        Settings(provider="cloud"),
        providers={"local": local_stub, "cloud": cloud_stub},
    )
    assert router_cloud.active_mode == "cloud"
    assert router_cloud.get_provider() is cloud_stub


def test_router_rejects_invalid_provider() -> None:
    """Verify AIRouter raises ProviderError for an invalid provider mode."""
    with pytest.raises(ProviderError, match="Invalid provider"):
        AIRouter(Settings(provider="invalid-mode"))


def test_brain_maintains_conversation_history_and_switches() -> None:
    """Verify ZetroBrain keeps session history and supports switching providers."""
    local_stub = _StubProvider("local", "llama3.2", reply="Local reply")
    cloud_stub = _StubProvider("cloud", "gpt-4o-mini", reply="Cloud reply")
    router = AIRouter(
        Settings(provider="local"),
        providers={"local": local_stub, "cloud": cloud_stub},
    )
    brain = ZetroBrain(router, system_prompt="System prompt")

    r1 = brain.ask("First question")
    assert r1.content == "Local reply"

    switch_msg = brain.switch_provider("cloud")
    assert "cloud" in switch_msg
    r2 = brain.ask("Second question")
    assert r2.content == "Cloud reply"

    # System + 2 user turns + 2 assistant turns = 5 messages
    assert len(brain.history) == 5
    assert [m.role for m in brain.history] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    # Cloud provider received full prior context
    assert len(cloud_stub.calls[0]) == 4


def test_brain_rolls_back_user_turn_on_provider_error() -> None:
    """Verify failed provider calls do not leave dangling user turns in history."""
    failing_stub = _StubProvider("local", "llama3.2", should_fail=True)
    router = AIRouter(
        Settings(provider="local"),
        providers={"local": failing_stub, "cloud": _StubProvider("cloud", "gpt-4o-mini")},
    )
    brain = ZetroBrain(router, system_prompt="System")

    with pytest.raises(ProviderError, match="failed intentionally"):
        brain.ask("Will fail")

    assert len(brain.history) == 1
    assert brain.history[0].role == "system"
