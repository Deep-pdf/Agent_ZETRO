"""Main desktop window for ZETRO built with PySide6."""

from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.settings_dialog import SettingsDialog
from interface.widgets import ChatPanel, MemoryPanel
from interface.worker import ChatWorker
from providers.base_provider import ProviderError, ProviderResponse


class ZetroMainWindow(QMainWindow):
    """Primary desktop window with sidebar controls and non-blocking chat."""

    def __init__(
        self,
        settings: Settings,
        brain: ZetroBrain,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._brain = brain
        self._logger = logging.getLogger("zetro.gui")
        self._thread: QThread | None = None
        self._worker: ChatWorker | None = None

        self.setWindowTitle("ZETRO")
        self.resize(1080, 720)
        self.setMinimumSize(780, 520)

        self._build_ui()
        self._sync_provider_ui()

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(250)
        sidebar.setMaximumWidth(360)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(14, 16, 14, 14)
        side_layout.setSpacing(10)

        brand = QLabel("ZETRO")
        brand.setObjectName("BrandTitle")
        side_layout.addWidget(brand)

        subtitle = QLabel("Personal Desktop AI Assistant")
        subtitle.setObjectName("BrandSubtitle")
        side_layout.addWidget(subtitle)

        provider_title = QLabel("AI Provider")
        provider_title.setObjectName("SectionTitle")
        side_layout.addWidget(provider_title)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["gemini", "openai", "ollama"])
        self.provider_combo.currentTextChanged.connect(self._on_provider_changed)
        side_layout.addWidget(self.provider_combo)

        self.model_label = QLabel("")
        self.model_label.setWordWrap(True)
        self.model_label.setStyleSheet("color: #aeb7c9; font-size: 9pt;")
        side_layout.addWidget(self.model_label)

        self.status_badge = QLabel("Ready")
        self.status_badge.setObjectName("StatusBadgeOk")
        self.status_badge.setWordWrap(True)
        side_layout.addWidget(self.status_badge)

        # Memory panel
        self.memory_panel = MemoryPanel(self._brain.memory_manager)
        self.memory_panel.status_message.connect(self._set_status)
        side_layout.addWidget(self.memory_panel, stretch=1)

        # Settings button
        self.settings_button = QPushButton("Settings")
        self.settings_button.clicked.connect(self._on_open_settings)
        side_layout.addWidget(self.settings_button)

        # Main chat panel
        self.chat_panel = ChatPanel()
        self.chat_panel.send_requested.connect(self._on_send_message)
        self.chat_panel.clear_requested.connect(self._on_clear_chat)

        splitter.addWidget(sidebar)
        splitter.addWidget(self.chat_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([290, 790])

        self.setCentralWidget(splitter)

    def _set_status(self, message: str, is_error: bool = False) -> None:
        """Update the sidebar connection/error status badge."""
        self.status_badge.setText(message)
        self.status_badge.setObjectName("StatusBadgeError" if is_error else "StatusBadgeOk")
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)

    def _sync_provider_ui(self) -> None:
        """Synchronize provider dropdown, model label, and chat header."""
        mode = self._brain.active_provider_name
        model = self._brain.active_model_name or "(not configured)"

        self.provider_combo.blockSignals(True)
        idx = self.provider_combo.findText(mode)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        self.provider_combo.blockSignals(False)

        self.model_label.setText(f"Model: {model}")
        self.chat_panel.header_title.setText(f"ZETRO Chat  |  {mode} : {model}")

    def _on_provider_changed(self, mode: str) -> None:
        if self._thread is not None:
            return
        try:
            self._brain.switch_provider(mode)
            self._sync_provider_ui()
            self._set_status(f"Connected mode: {mode}", is_error=False)
        except ProviderError as exc:
            self._set_status(str(exc), is_error=True)

    def _on_open_settings(self) -> None:
        if self._thread is not None:
            return
        dialog = SettingsDialog(self._settings, parent=self)
        if dialog.exec() == SettingsDialog.DialogCode.Accepted:
            new_settings = dialog.updated_settings()
            try:
                new_router = AIRouter(new_settings)
                self._settings = new_settings
                self._brain.update_router(new_router)
                self._sync_provider_ui()
                self._set_status(
                    f"Settings applied ({self._brain.active_provider_name})",
                    is_error=False,
                )
            except ProviderError as exc:
                self._set_status(str(exc), is_error=True)

    def _on_clear_chat(self) -> None:
        if self._thread is not None:
            return
        self._brain.clear_history()
        self.chat_panel.clear_messages()
        self._set_status("Session chat cleared", is_error=False)

    def _on_send_message(self, text: str) -> None:
        if self._thread is not None:
            return

        self.chat_panel.add_message("You", text, role="user")
        self.chat_panel.set_busy(True, provider_label=self._brain.active_provider_name)
        self.provider_combo.setEnabled(False)
        self.settings_button.setEnabled(False)
        self._set_status(f"Requesting {self._brain.active_provider_name}...", is_error=False)

        thread = QThread(self)
        worker = ChatWorker(self._brain, text)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_worker_finished)
        worker.error.connect(self._on_worker_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(self._cleanup_worker)

        self._thread = thread
        self._worker = worker
        thread.start()

    def _on_worker_finished(self, response: ProviderResponse) -> None:
        sender = f"ZETRO ({response.provider}:{response.model})"
        self.chat_panel.add_message(sender, response.content, role="assistant")
        self._set_status(f"Ready ({response.provider})", is_error=False)

    def _on_worker_error(self, error_msg: str) -> None:
        self.chat_panel.add_message("System", error_msg, role="system")
        self._set_status(error_msg, is_error=True)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self.chat_panel.set_busy(False)
        self.provider_combo.setEnabled(True)
        self.settings_button.setEnabled(True)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure background worker thread finishes cleanly before closing."""
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
        super().closeEvent(event)
