"""Unit tests for ZETRO's Fallout-inspired PySide6 desktop GUI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QMessageBox
import pytest

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from interface.worker import ChatWorker
from memory.manager import MemoryManager
from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class _StubProvider(BaseProvider):
    def __init__(self, name: str, model: str, reply: str = "Hello from RobCo stub", fail: bool = False) -> None:
        self._name = name
        self._model = model
        self._reply = reply
        self._fail = fail

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        if self._fail:
            raise ProviderError("Simulated provider failure")
        return ProviderResponse(content=self._reply, model=self._model, provider=self._name)


def _make_window(tmp_path: Path) -> ZetroMainWindow:
    settings = Settings(
        provider="gemini",
        gemini_api_key="super-secret-gemini-key",
        gemini_model="gemini-2.5-flash",
        openai_api_key="super-secret-openai-key",
        openai_model="gpt-4o-mini",
        ollama_model="llama3.2",
        db_path=tmp_path / "gui_fallout.sqlite3",
    )
    stubs = {
        "gemini": _StubProvider("gemini", "gemini-2.5-flash"),
        "openai": _StubProvider("cloud", "gpt-4o-mini"),
        "ollama": _StubProvider("local", "llama3.2"),
    }
    router = AIRouter(settings, providers=stubs)
    memory = MemoryManager(db_path=settings.db_path)
    brain = ZetroBrain(router, memory_manager=memory)
    theme = ThemeConfig(typing_animation_enabled=False)
    return ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=theme,
        auto_discover=False,
    )


def test_main_window_chassis_and_navigation(qapp: QApplication, tmp_path: Path) -> None:
    """Verify ZTRO-01 title, 5 mechanical tabs, and screen switching."""
    window = _make_window(tmp_path)
    assert "ZETRO" in window.windowTitle()
    assert "ZTRO-01" in window.windowTitle()
    assert [b.text() for b in window.nav_buttons] == [
        "[ STATUS ]",
        "[ TERMINAL ]",
        "[ TASKS ]",
        "[ MEMORY ]",
        "[ MODULES ]",
        "[ BROWSER ]",
        "[ AGENT CONTROL ]",
        "[ SETTINGS ]",
    ]
    assert window.stack.currentIndex() == 1  # Starts on [ TERMINAL ]

    for idx in range(8):
        window.switch_tab(idx)
        assert window.stack.currentIndex() == idx

    window.close()


def test_terminal_screen_boot_messages_and_loading(qapp: QApplication, tmp_path: Path) -> None:
    """Verify RobCo TerminalScreen boot text, messages, busy spinner, and clear."""
    window = _make_window(tmp_path)
    term = window.terminal_screen

    assert "ROBCO INDUSTRIES" in term.output_view.toPlainText()
    assert "USER@ZETRO:~$" in term.prompt_label.text()

    term.append_user_message("STATUS REPORT")
    term.append_ai_message("gemini", "gemini-2.5-flash", "ALL SYSTEMS NOMINAL.")
    content = term.output_view.toPlainText()
    assert "USER@ZETRO:~$ STATUS REPORT" in content
    assert "ALL SYSTEMS NOMINAL." in content

    term.set_busy(True)
    assert not term.send_button.isEnabled()
    assert "PROCESSING" in term.loading_label.text()

    term.set_busy(False)
    assert term.send_button.isEnabled()

    term.clear_terminal()
    assert "STATUS REPORT" not in term.output_view.toPlainText()
    window.close()


def test_status_and_modules_screens(qapp: QApplication, tmp_path: Path) -> None:
    """Verify StatusScreen telemetry and ModulesScreen registry."""
    window = _make_window(tmp_path)

    window.switch_tab(0)
    assert "GEMINI" in window.status_screen.detail_body.toPlainText()
    window.status_screen.category_list.setCurrentRow(1)
    assert "SQLITE3" in window.status_screen.detail_body.toPlainText()

    window.switch_tab(4)
    assert window.modules_screen.module_list.count() >= 5
    assert "GEMINI_CLOUD_LINK" in window.modules_screen.module_detail.toPlainText()
    window.close()


def test_memory_screen_add_search_and_delete_with_confirmation(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify MemoryScreen archives, searches, and confirms before purging."""
    window = _make_window(tmp_path)
    mem_screen = window.memory_screen

    mem_screen.add_input.setText("User prefers Pip-Boy phosphor green")
    mem_screen.add_button.click()
    mem_screen.add_input.setText("User uses Windows 10")
    mem_screen.add_button.click()
    assert mem_screen.memory_list.count() == 2

    # Search filter
    mem_screen.search_input.setText("Pip-Boy")
    assert mem_screen.memory_list.count() == 1

    mem_screen.search_input.clear()
    assert mem_screen.memory_list.count() == 2

    # Delete with confirmation
    mem_screen.memory_list.setCurrentRow(0)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        mem_screen.delete_button.click()
    assert mem_screen.memory_list.count() == 2

    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        mem_screen.delete_button.click()
    assert mem_screen.memory_list.count() == 1
    window.close()


def test_settings_screen_hides_api_keys_and_toggles_crt(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Verify SettingsScreen never exposes API keys and toggles CRT overlay."""
    window = _make_window(tmp_path)
    settings_screen = window.settings_screen

    for widget in settings_screen.findChildren(QLineEdit) + settings_screen.findChildren(QLabel):
        assert "super-secret" not in widget.text()

    settings_screen.provider_combo.setCurrentText("openai")
    settings_screen.openai_model_input.setText("gpt-4.1-mini")
    settings_screen.crt_checkbox.setChecked(False)
    settings_screen.theme_combo.setCurrentText("amber_crt")
    with (
        patch("interface.main_window.save_user_preferences"),
        patch("interface.main_window.save_voice_preferences"),
    ):
        settings_screen._on_apply()

    assert window._brain.active_provider_name == "openai"
    assert window._brain.active_model_name == "gpt-4.1-mini"
    assert window._theme.crt_effects_enabled is False
    assert window.crt_overlay.isHidden() is True
    window.close()


def test_chat_worker_emits_finished_and_error(qapp: QApplication, tmp_path: Path) -> None:
    """Verify ChatWorker emits `finished` on success and `error` on failure."""
    settings = Settings(provider="gemini", db_path=tmp_path / "worker.sqlite3")
    ok_router = AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1", reply="OK")})
    ok_worker = ChatWorker(ZetroBrain(ok_router), "Hello")

    results: list[ProviderResponse] = []
    ok_worker.finished.connect(results.append)
    ok_worker.run()
    assert len(results) == 1
    assert results[0].content == "OK"

    err_router = AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1", fail=True)})
    err_worker = ChatWorker(ZetroBrain(err_router), "Hello")
    errors: list[str] = []
    err_worker.error.connect(errors.append)
    err_worker.run()
    assert errors == ["Simulated provider failure"]
