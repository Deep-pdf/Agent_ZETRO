"""Mocked tests for automatic provider verification and Ollama model discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence
from unittest.mock import MagicMock, patch
import urllib.error

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from google.genai import errors as genai_errors
import httpx2
import openai
from PySide6.QtWidgets import QApplication
import pytest

from config.preferences import load_user_preferences, save_user_preferences
from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import (
    ConnectionStatus,
    DiscoverySnapshot,
    OllamaModelInfo,
    ProviderStatus,
    discover_ollama,
    verify_gemini,
    verify_openai,
)
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from interface.worker import DiscoveryWorker
from memory.manager import MemoryManager
from providers.base_provider import BaseProvider, ChatMessage, ProviderResponse


class _StubProvider(BaseProvider):
    def __init__(self, name: str, model: str) -> None:
        self._name = name
        self._model = model

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        return ProviderResponse(content="ok", model=self._model, provider=self._name)


def _mock_urlopen_json(payload: dict) -> MagicMock:
    fake_resp = MagicMock()
    fake_resp.read.return_value = json.dumps(payload).encode("utf-8")
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False
    return fake_resp


def test_ollama_discovery_multiple_models_and_selected_present() -> None:
    """Verify Ollama discovery returns all installed models and CONNECTED status."""
    payload = {
        "models": [
            {"name": "gemma3:4b", "size": 3000000000, "details": {"family": "gemma3", "parameter_size": "4B"}},
            {"name": "qwen3:1.7b", "size": 1500000000, "details": {"family": "qwen3", "parameter_size": "1.7B"}},
            {"name": "qwen3:4b", "size": 3200000000, "details": {"family": "qwen3", "parameter_size": "4B"}},
        ]
    }
    with patch("urllib.request.urlopen", return_value=_mock_urlopen_json(payload)):
        status, models = discover_ollama("http://localhost:11434", "qwen3:1.7b")

    assert status.status == ConnectionStatus.CONNECTED
    assert status.model == "qwen3:1.7b"
    assert status.available_models == ("gemma3:4b", "qwen3:1.7b", "qwen3:4b")
    assert len(models) == 3
    assert models[0].parameter_size == "4B"


def test_ollama_discovery_no_installed_models() -> None:
    """Verify Ollama reports NO LOCAL MODELS when /api/tags returns empty list."""
    with patch("urllib.request.urlopen", return_value=_mock_urlopen_json({"models": []})):
        status, models = discover_ollama("http://localhost:11434", "llama3.2")

    assert status.status == ConnectionStatus.NO_LOCAL_MODELS
    assert status.available_models == ()
    assert models == ()


def test_ollama_discovery_api_unavailable() -> None:
    """Verify Ollama reports DISCONNECTED when local API is unreachable."""
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
        status, models = discover_ollama("http://localhost:11434", "llama3.2")

    assert status.status == ConnectionStatus.DISCONNECTED
    assert models == ()


def test_ollama_discovery_selected_model_missing() -> None:
    """Verify Ollama reports MODEL NOT INSTALLED if configured model is absent."""
    payload = {"models": [{"name": "gemma3:4b"}, {"name": "qwen3:4b"}]}
    with patch("urllib.request.urlopen", return_value=_mock_urlopen_json(payload)):
        status, models = discover_ollama("http://localhost:11434", "llama3.2")

    assert status.status == ConnectionStatus.MODEL_NOT_INSTALLED
    assert status.model == "llama3.2"
    assert status.available_models == ("gemma3:4b", "qwen3:4b")
    assert len(models) == 2


def test_gemini_verification_statuses() -> None:
    """Verify Gemini reports CONNECTED, NOT CONFIGURED, AUTHENTICATION FAILED, QUOTA EXCEEDED."""
    # Missing key
    assert verify_gemini(None, "gemini-2.5-flash").status == ConnectionStatus.NOT_CONFIGURED

    # Valid connection
    ok_client = MagicMock()
    ok_client.models.get.return_value = MagicMock()
    ok_status = verify_gemini("valid-key", "gemini-2.5-flash", client=ok_client)
    assert ok_status.status == ConnectionStatus.CONNECTED

    # Invalid key (401)
    auth_client = MagicMock()
    auth_client.models.get.side_effect = genai_errors.APIError(
        401, {"error": {"message": "Invalid key"}}, None
    )
    assert verify_gemini("bad-key", "gemini-2.5-flash", client=auth_client).status == ConnectionStatus.AUTHENTICATION_FAILED

    # Invalid key reported as HTTP 400 (API_KEY_INVALID)
    bad_req_auth = MagicMock()
    bad_req_auth.models.get.side_effect = genai_errors.APIError(
        400, {"error": {"message": "API key not valid. Please pass a valid API key."}}, None
    )
    assert verify_gemini("bad-key", "gemini-2.5-flash", client=bad_req_auth).status == ConnectionStatus.AUTHENTICATION_FAILED

    # Probe generation option works when called by health check
    probe_client = MagicMock()
    probe_client.models.get.return_value = MagicMock()
    probe_client.models.generate_content.return_value = MagicMock()
    assert verify_gemini("valid-key", "gemini-2.5-flash", client=probe_client, probe_generation=True).status == ConnectionStatus.CONNECTED
    assert probe_client.models.generate_content.call_count == 1

    # Quota exceeded (429)
    quota_client = MagicMock()
    quota_client.models.get.side_effect = genai_errors.APIError(
        429, {"error": {"message": "Quota exceeded"}}, None
    )
    assert verify_gemini("key", "gemini-2.5-flash", client=quota_client).status == ConnectionStatus.QUOTA_EXCEEDED


def test_openai_verification_statuses() -> None:
    """Verify OpenAI reports NOT CONFIGURED, CONNECTED, AUTHENTICATION FAILED, DISCONNECTED."""
    assert verify_openai("", "gpt-4o-mini").status == ConnectionStatus.NOT_CONFIGURED

    ok_client = MagicMock()
    ok_client.models.retrieve.return_value = MagicMock()
    assert verify_openai("sk-valid", "gpt-4o-mini", client=ok_client).status == ConnectionStatus.CONNECTED

    dummy_req = httpx2.Request("GET", "https://api.openai.com/v1/models/gpt-4o-mini")
    dummy_resp = httpx2.Response(401, request=dummy_req)
    auth_client = MagicMock()
    auth_client.models.retrieve.side_effect = openai.AuthenticationError(
        "Invalid API key", response=dummy_resp, body=None
    )
    assert verify_openai("sk-bad", "gpt-4o-mini", client=auth_client).status == ConnectionStatus.AUTHENTICATION_FAILED

    net_client = MagicMock()
    net_client.models.retrieve.side_effect = openai.APIConnectionError(request=dummy_req)
    assert verify_openai("sk-valid", "gpt-4o-mini", client=net_client).status == ConnectionStatus.DISCONNECTED


def test_preferences_persist_without_touching_env(tmp_path: Path) -> None:
    """Verify selected provider and model persist in preferences JSON."""
    prefs_file = tmp_path / "prefs.json"
    initial = Settings(
        provider="ollama",
        gemini_model="gemini-2.5-flash",
        openai_model="gpt-4o-mini",
        ollama_model="gemma3:4b",
    )
    save_user_preferences(initial, prefs_path=prefs_file)

    loaded = load_user_preferences(Settings(), prefs_path=prefs_file)
    assert loaded.provider == "ollama"
    assert loaded.gemini_model == "gemini-2.5-flash"
    assert loaded.ollama_model == "gemma3:4b"


def test_gui_dynamic_model_dropdown_and_background_discovery(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify DiscoveryWorker, provider switching, and dynamic Ollama model dropdown."""
    settings = Settings(
        provider="ollama",
        gemini_api_key="gem-key",
        gemini_model="gemini-3.5-flash-lite",
        openai_model="gpt-4o-mini",
        ollama_model="missing-model",
        db_path=tmp_path / "disc_gui.sqlite3",
    )
    stubs = {
        "gemini": _StubProvider("gemini", "gemini-3.5-flash-lite"),
        "openai": _StubProvider("cloud", "gpt-4o-mini"),
        "ollama": _StubProvider("local", "missing-model"),
    }
    router = AIRouter(settings, providers=stubs)
    brain = ZetroBrain(router, memory_manager=MemoryManager(settings.db_path))

    with patch("interface.main_window.save_user_preferences"):
        window = ZetroMainWindow(
            settings=settings,
            brain=brain,
            theme=ThemeConfig(typing_animation_enabled=False),
            auto_discover=False,
        )

        # Simulate DiscoveryWorker emitting a snapshot off-thread
        snapshot = DiscoverySnapshot(
            gemini=ProviderStatus("gemini", ConnectionStatus.CONNECTED, "gemini-3.5-flash-lite", "OK", ("gemini-3.5-flash-lite",)),
            openai=ProviderStatus("openai", ConnectionStatus.NOT_CONFIGURED, "gpt-4o-mini", "No key", ("gpt-4o-mini",)),
            ollama=ProviderStatus("ollama", ConnectionStatus.MODEL_NOT_INSTALLED, "missing-model", "Missing", ("gemma3:4b", "qwen3:1.7b")),
            ollama_models=(
                OllamaModelInfo(name="gemma3:4b"),
                OllamaModelInfo(name="qwen3:1.7b"),
            ),
        )
        window.apply_discovery_snapshot(snapshot)

        # Missing configured Ollama model auto-selects first installed model
        assert window.model_combo.count() == 2
        assert window.model_combo.currentText() == "gemma3:4b"
        assert window.provider_status_label.text() == ConnectionStatus.CONNECTED

        # Switch to Gemini -> model dropdown updates to Gemini model
        window.provider_combo.setCurrentText("gemini")
        assert window.model_combo.currentText() == "gemini-3.5-flash-lite"
        assert window.provider_status_label.text() == ConnectionStatus.CONNECTED

        # Switch to OpenAI -> status shows NOT CONFIGURED
        window.provider_combo.setCurrentText("openai")
        assert window.provider_status_label.text() == ConnectionStatus.NOT_CONFIGURED

        # Test DiscoveryWorker directly with mocked discovery
        worker = DiscoveryWorker(settings, mode="all")
        emitted: list[DiscoverySnapshot] = []
        worker.finished.connect(emitted.append)
        with patch("interface.worker.run_full_discovery", return_value=snapshot):
            worker.run()
        assert len(emitted) == 1
        assert emitted[0].gemini.status == ConnectionStatus.CONNECTED

        window.close()
