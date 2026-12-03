"""Tests for ZETRO intelligent AUTO provider routing and fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
from unittest.mock import patch

from PySide6.QtWidgets import QApplication
import pytest

from config.settings import Settings
from core.brain import ZetroBrain
from core.classifier import RoutingRules, TaskClassifier
from core.discovery import ConnectionStatus, DiscoverySnapshot, ProviderStatus
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class _CountingStubProvider(BaseProvider):
    """Stub provider that counts API calls and can simulate failures."""

    def __init__(
        self,
        name: str,
        model: str,
        reply: str = "ok",
        should_fail: bool = False,
    ) -> None:
        self._name = name
        self._model = model
        self._reply = reply
        self._should_fail = should_fail
        self.call_count = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        self.call_count += 1
        if self._should_fail:
            raise ProviderError(f"{self._name} failed")
        return ProviderResponse(content=self._reply, model=self._model, provider=self._name)


def _online_snapshot() -> DiscoverySnapshot:
    return DiscoverySnapshot(
        gemini=ProviderStatus("gemini", ConnectionStatus.CONNECTED, "gemini-3.5-flash-lite", "OK"),
        openai=ProviderStatus("openai", ConnectionStatus.NOT_CONFIGURED, "gpt-4o-mini", "No key"),
        ollama=ProviderStatus("ollama", ConnectionStatus.CONNECTED, "gemma3:4b", "OK"),
    )


def test_classifier_routes_simple_and_complex_without_api_calls() -> None:
    """Verify TaskClassifier routes simple queries to Ollama and coding/reasoning to Gemini."""
    classifier = TaskClassifier()

    simple = classifier.classify("Hello!", is_online=True)
    assert simple.task_type == "simple"
    assert simple.target_provider == "ollama"

    coding = classifier.classify("Write a Python function to parse JSON cleanly.", is_online=True)
    assert coding.task_type == "complex"
    assert coding.target_provider == "gemini"

    reasoning = classifier.classify("Compare microservices vs monolith architecture.", is_online=True)
    assert reasoning.task_type == "complex"
    assert reasoning.target_provider == "gemini"

    offline = classifier.classify("Write a Python script for backups.", is_online=False)
    assert offline.target_provider == "ollama"


def test_classifier_supports_custom_routing_rules() -> None:
    """Verify RoutingRules can customize thresholds and target providers."""
    rules = RoutingRules(simple_provider="ollama", complex_provider="openai", complex_char_threshold=20)
    classifier = TaskClassifier(rules=rules)

    res = classifier.classify("This prompt is longer than twenty characters.", is_online=True)
    assert res.target_provider == "openai"


def test_auto_mode_routes_without_extra_api_calls() -> None:
    """Verify AUTO mode calls only the chosen provider (no classification API calls)."""
    gemini = _CountingStubProvider("gemini", "gemini-3.5-flash-lite", reply="Gemini answer")
    ollama = _CountingStubProvider("ollama", "gemma3:4b", reply="Ollama answer")
    openai = _CountingStubProvider("openai", "gpt-4o-mini", reply="OpenAI answer")

    router = AIRouter(
        Settings(provider="auto"),
        providers={"gemini": gemini, "ollama": ollama, "openai": openai},
        internet_check_fn=lambda: True,
    )
    router.update_availability(_online_snapshot())
    brain = ZetroBrain(router)

    r1 = brain.ask("Hi there")
    assert r1.content == "Ollama answer"
    assert ollama.call_count == 1
    assert gemini.call_count == 0

    r2 = brain.ask("Debug this Python traceback in my FastAPI router.")
    assert r2.content == "Gemini answer"
    assert gemini.call_count == 1
    assert ollama.call_count == 1
    assert openai.call_count == 0
    assert "Gemini" in r2.routing_reason


def test_auto_mode_offline_prefers_ollama() -> None:
    """Verify AUTO mode selects Ollama when internet is unavailable."""
    gemini = _CountingStubProvider("gemini", "gemini-3.5-flash-lite", reply="Gemini")
    ollama = _CountingStubProvider("ollama", "gemma3:4b", reply="Ollama offline")

    router = AIRouter(
        Settings(provider="auto"),
        providers={"gemini": gemini, "ollama": ollama},
        internet_check_fn=lambda: False,
    )
    router.update_availability(_online_snapshot())
    brain = ZetroBrain(router)

    res = brain.ask("Design a distributed Python cache architecture.")
    assert res.content == "Ollama offline"
    assert ollama.call_count == 1
    assert gemini.call_count == 0
    assert "Offline" in res.routing_reason


def test_auto_mode_fallback_on_failure_without_duplicating_history() -> None:
    """Verify AUTO mode falls back cleanly when primary provider fails."""
    failing_gemini = _CountingStubProvider("gemini", "gemini-3.5-flash-lite", should_fail=True)
    healthy_ollama = _CountingStubProvider("ollama", "gemma3:4b", reply="Fallback Ollama")

    router = AIRouter(
        Settings(provider="auto"),
        providers={"gemini": failing_gemini, "ollama": healthy_ollama},
        internet_check_fn=lambda: True,
    )
    router.update_availability(_online_snapshot())
    brain = ZetroBrain(router)

    res = brain.ask("Write a Python class for a binary tree.")
    assert res.content == "Fallback Ollama"
    assert failing_gemini.call_count == 1
    assert healthy_ollama.call_count == 1
    assert "Fallback to OLLAMA" in res.routing_reason

    # System + 1 user + 1 assistant = 3 (no duplicate user message)
    assert len(brain.history) == 3
    assert [m.role for m in brain.history] == ["system", "user", "assistant"]


def test_manual_mode_never_silently_switches_on_failure() -> None:
    """Verify manual provider selection overrides AUTO and never falls back silently."""
    failing_gemini = _CountingStubProvider("gemini", "gemini-3.5-flash-lite", should_fail=True)
    healthy_ollama = _CountingStubProvider("ollama", "gemma3:4b", reply="Ollama")

    router = AIRouter(
        Settings(provider="gemini"),
        providers={"gemini": failing_gemini, "ollama": healthy_ollama},
        internet_check_fn=lambda: True,
    )
    brain = ZetroBrain(router)

    with pytest.raises(ProviderError, match="gemini failed"):
        brain.ask("Hi")

    assert failing_gemini.call_count == 1
    assert healthy_ollama.call_count == 0
    assert len(brain.history) == 1  # user turn rolled back


def test_gui_auto_mode_and_routing_reason_display(qapp: QApplication, tmp_path: Path) -> None:
    """Verify GUI selector includes AUTO and displays routing reason on response."""
    settings = Settings(provider="auto", db_path=tmp_path / "auto_gui.sqlite3")
    stubs = {
        "gemini": _CountingStubProvider("gemini", "gemini-3.5-flash-lite", reply="Gem"),
        "openai": _CountingStubProvider("openai", "gpt-4o-mini", reply="OAI"),
        "ollama": _CountingStubProvider("ollama", "gemma3:4b", reply="Oll"),
    }
    router = AIRouter(settings, providers=stubs, internet_check_fn=lambda: True)
    brain = ZetroBrain(router)

    with patch("interface.main_window.save_user_preferences"):
        window = ZetroMainWindow(
            settings=settings,
            brain=brain,
            theme=ThemeConfig(typing_animation_enabled=False),
            auto_discover=False,
        )
        assert window.provider_combo.findText("auto") >= 0
        assert window.provider_combo.currentText() == "auto"

        window._on_worker_finished(
            ProviderResponse(
                content="Hello!",
                model="gemma3:4b",
                provider="ollama",
                routing_reason="Simple everyday conversation -> Ollama",
            )
        )
        assert "Simple everyday conversation -> Ollama" in window.terminal_screen.route_label.text()
        window.close()
