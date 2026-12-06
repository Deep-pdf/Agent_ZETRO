"""Tests for PHASE 20.1 — Groq & provider-independent startup health checks."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from config.config_manager import ConfigManager
from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import ConnectionStatus, ProviderStatus
from core.health import HealthStatus, run_health_check
from core.router import AIRouter
from security.credential_manager import CredentialManager


def test_groq_selected_and_configured_offline_passes() -> None:
    s = Settings(
        provider="groq",
        groq_api_key="gsk_test_mock_key_value",
        groq_model="openai/gpt-oss-120b",
    )
    report = run_health_check(s, verify_connectivity=False)
    assert report.is_healthy is True
    groq_item = next(c for c in report.checks if c.name == "Groq")
    assert groq_item.passed is True
    assert HealthStatus.CONFIGURED in groq_item.message
    assert HealthStatus.CREDENTIAL_AVAILABLE in groq_item.message
    assert HealthStatus.MODEL_SELECTED in groq_item.message
    assert HealthStatus.ACTIVE in groq_item.message


def test_groq_selected_missing_credential_fails_with_diagnostic() -> None:
    s = Settings(
        provider="groq",
        groq_api_key=None,
        groq_model="llama-3.3-70b-versatile",
    )
    report = run_health_check(s, verify_connectivity=True)
    assert report.is_healthy is False
    groq_item = next(c for c in report.checks if c.name == "Groq")
    assert groq_item.passed is False
    assert "API credential unavailable" in groq_item.message


def test_groq_credential_invalid_fails_with_diagnostic() -> None:
    s = Settings(
        provider="groq",
        groq_api_key="gsk_invalid_key",
        groq_model="llama-3.3-70b-versatile",
    )
    mock_status = ProviderStatus(
        provider="groq",
        status=ConnectionStatus.AUTHENTICATION_FAILED,
        model="llama-3.3-70b-versatile",
        detail="Groq authentication failed (invalid API key).",
    )
    with patch("core.health.verify_groq", return_value=mock_status):
        report = run_health_check(s, verify_connectivity=True)
    assert report.is_healthy is False
    groq_item = next(c for c in report.checks if c.name == "Groq")
    assert groq_item.passed is False
    assert "Connection test failed" in groq_item.message
    assert ConnectionStatus.AUTHENTICATION_FAILED in groq_item.message


def test_groq_model_unavailable_fails_with_diagnostic() -> None:
    s = Settings(
        provider="groq",
        groq_api_key="gsk_valid_key",
        groq_model="obsolete-model-xyz",
    )
    mock_status = ProviderStatus(
        provider="groq",
        status=ConnectionStatus.MODEL_UNAVAILABLE,
        model="obsolete-model-xyz",
        detail="Groq model 'obsolete-model-xyz' is unavailable in your account.",
    )
    with patch("core.health.verify_groq", return_value=mock_status):
        report = run_health_check(s, verify_connectivity=True)
    assert report.is_healthy is False
    groq_item = next(c for c in report.checks if c.name == "Groq")
    assert groq_item.passed is False
    assert "Selected model unavailable" in groq_item.message


def test_groq_api_temporarily_unavailable_fails_cleanly() -> None:
    s = Settings(
        provider="groq",
        groq_api_key="gsk_valid_key",
        groq_model="llama-3.3-70b-versatile",
    )
    mock_status = ProviderStatus(
        provider="groq",
        status=ConnectionStatus.NETWORK_ERROR,
        model="llama-3.3-70b-versatile",
        detail="Network error contacting Groq API.",
    )
    with patch("core.health.verify_groq", return_value=mock_status):
        report = run_health_check(s, verify_connectivity=True)
    assert report.is_healthy is False
    groq_item = next(c for c in report.checks if c.name == "Groq")
    assert groq_item.passed is False
    assert ConnectionStatus.NETWORK_ERROR in groq_item.message


def test_groq_connected_and_selected_passes_without_failing_optional_providers() -> None:
    s = Settings(
        provider="groq",
        groq_api_key="gsk_valid_key",
        groq_model="openai/gpt-oss-120b",
        openai_api_key=None,
        gemini_api_key=None,
    )
    mock_status = ProviderStatus(
        provider="groq",
        status=ConnectionStatus.CONNECTED,
        model="openai/gpt-oss-120b",
        detail="Groq API verified (minimal request succeeded).",
        available_models=("openai/gpt-oss-120b",),
    )
    with patch("core.health.verify_groq", return_value=mock_status):
        report = run_health_check(s, verify_connectivity=True)
    assert report.is_healthy is True
    groq_item = next(c for c in report.checks if c.name == "Groq")
    assert HealthStatus.CONNECTED in groq_item.message
    assert HealthStatus.ACTIVE in groq_item.message
    assert "gsk_valid_key" not in report.format_report()


def test_switching_terminal_and_gui_to_groq_persists_and_matches_health_check(
    qapp, tmp_path: Path
) -> None:
    cfg_path = tmp_path / "zetro_config.json"
    class _MemBackend:
        def __init__(self) -> None:
            self._data: dict[tuple[str, str], str] = {}

        def get_password(self, service: str, key: str) -> str | None:
            return self._data.get((service, key))

        def set_password(self, service: str, key: str, val: str) -> None:
            self._data[(service, key)] = val

        def delete_password(self, service: str, key: str) -> None:
            self._data.pop((service, key), None)

    backend = _MemBackend()
    cred_mgr = CredentialManager(backend=backend)
    cred_mgr.save_credential("groq", "gsk_persisted_test_key_123456")

    # 1. Switch provider to groq via terminal flow (ZetroBrain + ConfigManager)
    cm1 = ConfigManager(config_path=cfg_path, credential_manager=cred_mgr)
    cm1.set_provider("ollama")
    brain = ZetroBrain(AIRouter(cm1.to_settings()))
    brain.switch_provider("groq")
    cm1.set_provider(brain.active_provider_name)
    cm1.set_model("groq", "openai/gpt-oss-120b")

    # 2. Restart (new ConfigManager instance) and verify GUI, terminal, and health check agree
    cm2 = ConfigManager(config_path=cfg_path, credential_manager=cred_mgr)
    restored = cm2.to_settings()
    assert restored.provider == "groq"
    assert restored.groq_model == "openai/gpt-oss-120b"

    mock_status = ProviderStatus(
        provider="groq",
        status=ConnectionStatus.CONNECTED,
        model="openai/gpt-oss-120b",
        detail="Groq API verified.",
    )
    with patch("core.health.verify_groq", return_value=mock_status):
        report = run_health_check(restored, verify_connectivity=True)
    assert report.is_healthy is True

    from interface.screens import SettingsScreen
    from interface.theme import ThemeConfig

    gui = SettingsScreen(cm2.to_settings(), ThemeConfig(), config_manager=cm2)
    assert gui.provider_combo.currentText().lower() == "groq" or gui.provider_combo.currentData() == "groq"
    gui.close()
