"""Tests for OS-backed CredentialManager, GroqProvider, Free Mode, and Cloud Provider GUI."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx2
import pytest
from keyring.errors import PasswordDeleteError

from config.settings import Settings
from core.discovery import ConnectionStatus, verify_groq
from core.router import AIRouter
from interface.screens import SettingsScreen
from interface.theme import ThemeConfig
from providers.base_provider import ChatMessage, ProviderError
from providers.groq_provider import GroqProvider
from security.credential_manager import (
    CredentialManager,
    CredentialValidationError,
    SecureStorageError,
)
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry
from voice.config import VoiceSettings


class _InMemoryKeyring:
    """Thread-safe mock OS keyring backend (never touches real Windows Vault)."""

    def __init__(self) -> None:
        self.store: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, username: str, password: str) -> None:
        self.store[(service, username)] = password

    def get_password(self, service: str, username: str) -> str | None:
        return self.store.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        if (service, username) not in self.store:
            raise PasswordDeleteError("Not found")
        del self.store[(service, username)]


def test_credential_save_retrieve_replace_delete_and_restart_persistence(caplog: pytest.LogCaptureFixture) -> None:
    """Verify save, retrieve, replace, delete, restart persistence, and zero log leakage."""
    caplog.set_level(logging.DEBUG)
    backend = _InMemoryKeyring()
    cm1 = CredentialManager(backend=backend)
    secret1 = "gsk_fake_key_first_123456"
    secret2 = "gsk_fake_key_second_654321"

    cm1.save_credential("groq", secret1)
    assert cm1.has_credential("groq") is True
    assert cm1.get_credential("groq", env_fallback="gsk_env_fallback_999999") == secret1

    # Replace credential
    cm1.save_credential("groq", secret2)
    assert cm1.get_credential("groq") == secret2

    # Simulated restart: new CredentialManager instance on same OS backend
    cm2 = CredentialManager(backend=backend)
    assert cm2.get_credential("groq") == secret2

    # Delete credential
    assert cm2.delete_credential("groq") is True
    assert cm2.delete_credential("groq") is False
    assert cm2.has_credential("groq") is False

    # Ensure no raw secret appeared in logs
    assert secret1 not in caplog.text
    assert secret2 not in caplog.text


def test_secure_storage_failure_refuses_plaintext_fallback() -> None:
    """Plaintext or failing backends must raise SecureStorageError and never fall back."""

    class PlaintextKeyring:
        pass

    cm = CredentialManager(backend=PlaintextKeyring())
    with pytest.raises(SecureStorageError, match="Refusing"):
        cm.save_credential("groq", "gsk_fake_key_1234567890")

    with pytest.raises(CredentialValidationError):
        cm.validate_credential_format("groq", "sk-wrong-prefix-123456")

    with pytest.raises(CredentialValidationError):
        cm.validate_credential_format("gemini", "your_api_key_here")

    # Non-AIza Gemini API keys must be accepted
    assert cm.validate_credential_format("gemini", "custom-gemini-key-1234567890") == "custom-gemini-key-1234567890"


def test_groq_chat_streaming_tools_and_errors(tmp_path: Path) -> None:
    """Verify GroqProvider chat, streaming, tool calling, capability gating, and error redaction."""
    req = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    secret = "gsk_fake_secret_token_987654"

    # 1. Normal chat + streaming
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Groq hello!", tool_calls=[]))]
        ),
        iter(
            [
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Chunk1 "))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Chunk2"))]),
            ]
        ),
    ]
    gp = GroqProvider(api_key=secret, model="llama-3.3-70b-versatile", client=mock_client)
    assert gp.supports_tools() is True
    assert gp.generate([ChatMessage(role="user", content="Hi")]).content == "Groq hello!"
    assert "".join(gp.generate_stream([ChatMessage(role="user", content="Hi")])) == "Chunk1 Chunk2"

    # Unsupported model for tool calling
    gp_whisper = GroqProvider(api_key=secret, model="whisper-large-v3", client=mock_client)
    assert gp_whisper.supports_tools() is False

    # 2. HTTP 401 & 429 & secret redaction
    mock_client.chat.completions.create.side_effect = groq.AuthenticationError(
        f"Invalid API key {secret}",
        response=httpx2.Response(401, request=req),
        body=None,
    )
    with pytest.raises(ProviderError, match="authentication failed") as exc_auth:
        gp.generate([ChatMessage(role="user", content="Hi")])
    assert secret not in str(exc_auth.value)

    mock_client.chat.completions.create.side_effect = groq.RateLimitError(
        "Quota exceeded",
        response=httpx2.Response(429, request=req),
        body=None,
    )
    with pytest.raises(ProviderError, match="429"):
        gp.generate([ChatMessage(role="user", content="Hi")])

    # 3. Groq tool calling via TaskExecutor + universal ToolRegistry + PermissionManager
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "groq_created.txt"
    tool_client = MagicMock()
    tool_client.chat.completions.create.side_effect = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="g1",
                                function=SimpleNamespace(
                                    name="create_text_file",
                                    arguments=json.dumps({"path": str(target), "content": "via Groq"}),
                                ),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"action": "final_answer", "answer": "Created via Groq."}',
                        tool_calls=[],
                    )
                )
            ]
        ),
    ]
    gp_tools = GroqProvider(api_key=secret, model="llama-3.3-70b-versatile", client=tool_client)
    pm = PermissionManager(allowed_dirs=(ws,), mode=PermissionMode.FULL_CONTROL)
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    settings = Settings(
        provider="groq",
        groq_api_key=secret,
        groq_model="llama-3.3-70b-versatile",
        base_dir=tmp_path,
        allowed_dirs=(ws,),
    )
    router = AIRouter(settings, providers={"groq": gp_tools})
    ex = TaskExecutor(
        router=router,
        task_manager=tm,
        tool_registry=create_default_registry(),
        permission_manager=pm,
        path_resolver=SmartPathResolver(pm),
    )
    rec, _ = tm.create_task("Create groq_created.txt", source="text", provider="groq", model="llama-3.3-70b-versatile")
    out = ex.execute(rec.id, rec.original_request)
    assert out.status == TaskStatus.COMPLETED
    assert target.read_text(encoding="utf-8") == "via Groq"


def test_verify_groq_and_free_mode_routing(tmp_path: Path) -> None:
    """verify_groq handles connected/auth/quota/network; FREE MODE ONLY blocks paid OpenAI."""
    req = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    ok_client = MagicMock()
    ok_client.models.list.return_value = SimpleNamespace(
        data=[SimpleNamespace(id="llama-3.3-70b-versatile"), SimpleNamespace(id="llama-3.1-8b-instant")]
    )
    ok_client.chat.completions.create.return_value = MagicMock()
    st = verify_groq("gsk_valid_key_123456", "llama-3.3-70b-versatile", client=ok_client)
    assert st.status == ConnectionStatus.CONNECTED
    assert "llama-3.3-70b-versatile" in st.available_models

    quota_client = MagicMock()
    quota_client.models.list.side_effect = groq.RateLimitError(
        "Rate limit", response=httpx2.Response(429, request=req), body=None
    )
    assert verify_groq("gsk_valid_key_123456", "llama-3.3-70b-versatile", client=quota_client).status == ConnectionStatus.QUOTA_EXCEEDED

    # FREE MODE ONLY: OpenAI paid model is never ready in AUTO mode
    settings = Settings(
        provider="auto",
        openai_api_key="sk-fake-1234567890",
        openai_model="gpt-5.5",
        gemini_api_key="AIzaFakeKey123456789012",
        gemini_model="gemini-3.5-flash-lite",
        groq_api_key="gsk_fake_key_1234567890",
        groq_model="llama-3.3-70b-versatile",
        ollama_model="qwen3:4b",
        free_mode_only=True,
        base_dir=tmp_path,
        allowed_dirs=(tmp_path,),
    )
    router = AIRouter(settings, internet_check_fn=lambda: True)
    decision = router.resolve_for_query("hello")
    assert "openai" not in (decision.provider_key, *decision.fallback_order)


def test_gui_cloud_provider_cards_clear_and_mask_keys(qapp, tmp_path: Path) -> None:
    """Entering a key in SettingsScreen saves to OS store, clears input, and never reveals the key."""
    backend = _InMemoryKeyring()
    cm = CredentialManager(backend=backend)
    settings = Settings(base_dir=tmp_path, allowed_dirs=(tmp_path,))
    screen = SettingsScreen(settings, ThemeConfig(), VoiceSettings(), credential_manager=cm)

    card = screen._provider_cards["groq"]
    secret = "gsk_gui_test_key_1234567890"
    card.key_input.setText(secret)
    card.save_button.click()

    assert card.key_input.text() == ""
    assert "API KEY SAVED" in card.masked_indicator.text()
    assert secret not in card.masked_indicator.text()
    assert secret not in card.status_label.text()
    assert cm.get_credential("groq") == secret

    card.remove_button.click()
    assert cm.has_credential("groq") is False
    assert card.masked_indicator.text() == "NOT CONFIGURED"


def test_gui_direct_api_keys_apply_save_test_and_remove_sync(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Entering Gemini/OpenAI/Groq keys directly in Settings GUI works across Apply, Save, Test, and Remove."""
    from dataclasses import replace
    from unittest.mock import patch
    from config.config_manager import ConfigManager
    from core.brain import ZetroBrain
    from core.discovery import DiscoverySnapshot, OllamaModelInfo, ProviderStatus
    from interface.main_window import ZetroMainWindow
    from memory.manager import MemoryManager

    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    backend = _InMemoryKeyring()
    cm = CredentialManager(backend=backend)
    cfg = ConfigManager(
        config_path=tmp_path / "ZETRO" / "config.json",
        legacy_prefs_path=tmp_path / "missing_legacy.json",
        credential_manager=cm,
        use_keyring=True,
    )
    settings = cfg.to_settings()
    brain = ZetroBrain(AIRouter(settings), memory_manager=MemoryManager(db_path=tmp_path / "m.sqlite3"))

    fake_snapshot = DiscoverySnapshot(
        gemini=ProviderStatus("gemini", ConnectionStatus.CONNECTED, "gemini-2.5-flash", "OK", ("gemini-2.5-flash",)),
        openai=ProviderStatus("openai", ConnectionStatus.CONNECTED, "gpt-4o-mini", "OK", ("gpt-4o-mini",)),
        groq=ProviderStatus("groq", ConnectionStatus.CONNECTED, "llama-3.3-70b-versatile", "OK", ("llama-3.3-70b-versatile",)),
        ollama=ProviderStatus("ollama", ConnectionStatus.DISCONNECTED, "llama3.2", "Offline"),
        ollama_models=(),
    )

    with (
        patch("interface.worker.run_full_discovery", return_value=fake_snapshot),
        patch("interface.worker.verify_gemini", return_value=fake_snapshot.gemini),
        patch("interface.worker.verify_openai", return_value=fake_snapshot.openai),
        patch("interface.worker.verify_groq", return_value=fake_snapshot.groq),
    ):
        win = ZetroMainWindow(
            settings=settings,
            brain=brain,
            theme=ThemeConfig(typing_animation_enabled=False),
            config_manager=cfg,
            credential_manager=cm,
            auto_discover=False,
        )

        # 1. Type Gemini + OpenAI keys directly in cards and click [ APPLY CONFIGURATION ] without clicking [ SAVE API KEY ]
        gem_key = "AIzaFakeDirectApplyKey123456"
        oai_key = "sk-FakeDirectApplyKey123456"
        win.settings_screen.provider_combo.setCurrentText("gemini")
        win.settings_screen._provider_cards["gemini"].key_input.setText(gem_key)
        win.settings_screen._provider_cards["openai"].key_input.setText(oai_key)
        win.settings_screen._on_apply()

        assert cm.get_credential("gemini") == gem_key
        assert cm.get_credential("openai") == oai_key
        assert win._brain.active_provider_name == "gemini"
        assert win._settings.gemini_api_key == gem_key
        assert win._settings.openai_api_key == oai_key
        assert win._brain.router.get_provider("gemini")._api_key == gem_key
        assert win._brain.router.get_provider("openai")._api_key == oai_key
        assert win.settings_screen._provider_cards["gemini"].key_input.text() == ""

        # 2. Save Groq key via [ SAVE API KEY ], then click [ APPLY CONFIGURATION ] -> key must NOT be wiped
        groq_key = "gsk_FakeDirectSaveKey123456"
        groq_card = win.settings_screen._provider_cards["groq"]
        groq_card.key_input.setText(groq_key)
        groq_card.save_button.click()
        assert win._settings.groq_api_key == groq_key
        assert win.settings_screen._settings.groq_api_key == groq_key

        win.settings_screen._on_apply()
        assert win._settings.groq_api_key == groq_key
        assert win._brain.router.get_provider("groq")._api_key == groq_key

        # 3. Type a new Gemini key and click [ TEST CONNECTION ] directly -> saves key & updates status
        gem_key_2 = "AIzaFakeDirectTestKey654321"
        gem_card = win.settings_screen._provider_cards["gemini"]
        gem_card.key_input.setText(gem_key_2)
        gem_card.test_button.click()
        assert cm.get_credential("gemini") == gem_key_2
        assert win._settings.gemini_api_key == gem_key_2
        # Wait briefly for connection & discovery worker threads to deliver results
        import time
        for _ in range(100):
            qapp.processEvents()
            if (
                not win._conn_threads
                and win._discovery_thread is None
                and gem_card.status_label.text() == ConnectionStatus.CONNECTED
            ):
                break
            time.sleep(0.02)
        assert gem_card.status_label.text() == ConnectionStatus.CONNECTED
        assert win.provider_status_label.text() == ConnectionStatus.CONNECTED

        # 4. Removing Gemini key clears it from both keyring and live runtime Settings/Router
        gem_card.remove_button.click()
        assert cm.has_credential("gemini") is False
        assert win._settings.gemini_api_key is None
        assert win._brain.router.get_provider("gemini")._api_key == ""
        win.close()


def test_launch_gui_opens_settings_when_gemini_key_missing(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GUI startup must NOT abort with ZETRO STARTUP FAULT when Gemini API key is missing."""
    from dataclasses import replace
    from unittest.mock import patch
    from PySide6.QtWidgets import QMessageBox
    from config.config_manager import ConfigManager
    from interface.app import launch_gui
    from interface.main_window import ZetroMainWindow

    for var in ("GEMINI_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    backend = _InMemoryKeyring()
    cm_cred = CredentialManager(backend=backend)
    cfg = ConfigManager(
        config_path=tmp_path / "ZETRO" / "config.json",
        legacy_prefs_path=tmp_path / "missing_legacy.json",
        credential_manager=cm_cred,
        use_keyring=True,
    )
    cfg.set_provider("gemini")
    cfg.set_model("gemini", "gemini-2.5-flash")
    settings = replace(
        cfg.to_settings(),
        gemini_api_key=None,
        db_path=tmp_path / "gui_startup.sqlite3",
        log_dir=tmp_path / "logs",
    )

    with (
        patch.object(QMessageBox, "critical") as mock_crit,
        patch.object(ZetroMainWindow, "start_discovery"),
        patch.object(ZetroMainWindow, "show"),
    ):
        rc = launch_gui(settings=settings, config_manager=cfg)

    assert rc == 0
    mock_crit.assert_not_called()
    windows = [
        w
        for w in qapp.topLevelWidgets()
        if isinstance(w, ZetroMainWindow) and w._settings.db_path == settings.db_path
    ]
    assert windows
    win = windows[0]
    assert win.stack.currentIndex() == win.TAB_NAMES.index("SETTINGS")  # [ SETTINGS ] tab
    win.close()
