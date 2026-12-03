"""Unit tests for the ZETRO PySide6 desktop GUI components."""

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
from interface.settings_dialog import SettingsDialog
from interface.worker import ChatWorker
from memory.manager import MemoryManager
from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class _StubProvider(BaseProvider):
    def __init__(self, name: str, model: str, reply: str = "Hello from GUI stub", fail: bool = False) -> None:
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


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_window(tmp_path: Path) -> ZetroMainWindow:
    settings = Settings(
        provider="gemini",
        gemini_api_key="sk-secret-never-show",
        gemini_model="gemini-2.5-flash",
        openai_api_key="sk-openai-never-show",
        openai_model="gpt-4o-mini",
        ollama_model="llama3.2",
        db_path=tmp_path / "gui_test.sqlite3",
    )
    stubs = {
        "gemini": _StubProvider("gemini", "gemini-2.5-flash"),
        "openai": _StubProvider("cloud", "gpt-4o-mini"),
        "ollama": _StubProvider("local", "llama3.2"),
    }
    router = AIRouter(settings, providers=stubs)
    memory = MemoryManager(db_path=settings.db_path)
    brain = ZetroBrain(router, memory_manager=memory)
    return ZetroMainWindow(settings=settings, brain=brain)


def test_main_window_title_and_provider_switching(qapp: QApplication, tmp_path: Path) -> None:
    """Verify window title, provider selector, and model label updates."""
    window = _make_window(tmp_path)
    assert window.windowTitle() == "ZETRO"
    assert window.provider_combo.currentText() == "gemini"
    assert "gemini-2.5-flash" in window.model_label.text()

    window.provider_combo.setCurrentText("ollama")
    assert window._brain.active_provider_name == "ollama"
    assert "llama3.2" in window.model_label.text()
    window.close()


def test_chat_panel_bubbles_typing_and_clear(qapp: QApplication, tmp_path: Path) -> None:
    """Verify ChatPanel adds bubbles, toggles typing indicator, and clears."""
    window = _make_window(tmp_path)
    panel = window.chat_panel

    panel.add_message("You", "Hi ZETRO", role="user")
    panel.add_message("ZETRO", "Hello!", role="assistant")
    # 2 message rows + 1 trailing stretch
    assert panel.messages_layout.count() == 3

    panel.set_busy(True, provider_label="gemini")
    assert panel.typing_label.isVisibleTo(panel) or panel.typing_label.text() != ""
    assert not panel.send_button.isEnabled()

    panel.set_busy(False)
    assert panel.send_button.isEnabled()

    panel.clear_messages()
    assert panel.messages_layout.count() == 1
    window.close()


def test_memory_panel_add_and_delete_with_confirmation(qapp: QApplication, tmp_path: Path) -> None:
    """Verify MemoryPanel adds memories and requires confirmation to delete."""
    window = _make_window(tmp_path)
    mem_panel = window.memory_panel

    mem_panel.add_input.setText("User prefers dark mode")
    mem_panel.add_button.click()
    assert mem_panel.memory_list.count() == 1

    mem_panel.memory_list.setCurrentRow(0)
    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
        mem_panel.delete_button.click()
    assert mem_panel.memory_list.count() == 1

    with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
        mem_panel.delete_button.click()
    assert mem_panel.memory_list.count() == 0
    window.close()


def test_settings_dialog_hides_api_keys_and_updates_models(qapp: QApplication) -> None:
    """Verify SettingsDialog never exposes raw API keys and updates model names."""
    settings = Settings(
        provider="gemini",
        gemini_api_key="super-secret-gemini-key",
        gemini_model="gemini-2.5-flash",
        openai_api_key="super-secret-openai-key",
        openai_model="gpt-4o-mini",
        ollama_model="llama3.2",
    )
    dialog = SettingsDialog(settings)

    # Ensure raw secrets do not appear in any child widget text
    for widget in dialog.findChildren(QLineEdit) + dialog.findChildren(QLabel):
        assert "super-secret" not in widget.text()

    dialog.provider_combo.setCurrentText("openai")
    dialog.openai_model_input.setText("gpt-4.1-mini")
    updated = dialog.updated_settings()

    assert updated.provider == "openai"
    assert updated.openai_model == "gpt-4.1-mini"
    assert updated.gemini_api_key == "super-secret-gemini-key"
    dialog.close()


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
