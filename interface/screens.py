"""Fallout-inspired Pip-Boy and RobCo Terminal screens for ZETRO."""

from __future__ import annotations

from dataclasses import replace
import html
import os
from pathlib import Path
import platform
import sys
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config.config_manager import ConfigManager
from config.settings import Settings
from core.brain import ZetroBrain
from core.capabilities import inspect_provider_capabilities
from core.discovery import ConnectionStatus, DiscoverySnapshot, ProviderStatus
from core.router import AIRouter
from interface.theme import ThemeConfig
from memory.manager import MemoryManager
from security.credential_manager import (
    CredentialManager,
    CredentialValidationError,
    SecureStorageError,
)
from security.permissions import PermissionErrorDetail, PermissionManager, PermissionMode
from voice.audio import AudioError, list_microphones, test_microphone_quality
from voice.config import VoiceSettings
from voice.tts import LocalTTS


class WaveformBar(QWidget):
    """Lightweight Fallout-style phosphor waveform visualizer for voice I/O."""

    def __init__(self, theme: ThemeConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._level = 0.0
        self._active = False
        self._phase = 0
        self.setFixedSize(110, 22)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(90)
        self._anim_timer.timeout.connect(self._on_tick)

    def apply_theme(self, theme: ThemeConfig) -> None:
        self._theme = theme
        self.update()

    def set_active(self, active: bool, level: float = 0.35) -> None:
        self._active = active
        self._level = max(0.05, min(1.0, level))
        if active:
            if not self._anim_timer.isActive():
                self._anim_timer.start()
        else:
            self._anim_timer.stop()
            self._level = 0.0
        self.update()

    def set_level(self, level: float) -> None:
        self._level = max(0.05, min(1.0, level))
        self.update()

    def _on_tick(self) -> None:
        self._phase = (self._phase + 1) % 12
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        p = self._theme.get_palette()
        bars = 14
        bar_w = 5
        gap = 3
        h = self.height() - 4

        for i in range(bars):
            if self._active:
                wave = 0.4 + 0.6 * abs(((i + self._phase) % 6) - 3) / 3.0
                bar_h = max(3, int(h * self._level * wave))
                color = QColor(p.primary)
            else:
                bar_h = 3
                color = QColor(p.muted)
            x = i * (bar_w + gap)
            y = (self.height() - bar_h) // 2
            painter.fillRect(x, y, bar_w, bar_h, color)

        painter.end()


class TerminalScreen(QWidget):
    """RobCo-style AI mainframe terminal screen."""

    send_requested = Signal(str)
    clear_requested = Signal()
    ptt_clicked = Signal()
    continuous_toggled = Signal()
    stop_speaking_clicked = Signal()
    mute_toggled = Signal()

    _SPINNER_FRAMES = ("|", "/", "-", "\\")

    def __init__(self, theme: ThemeConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme = theme
        self._cursor_visible = True
        self._spinner_index = 0
        self._typing_buffer = ""
        self._typing_pos = 0
        self._typing_timer = QTimer(self)
        self._typing_timer.setInterval(16)
        self._typing_timer.timeout.connect(self._on_type_tick)

        self._cursor_timer = QTimer(self)
        self._cursor_timer.setInterval(520)
        self._cursor_timer.timeout.connect(self._on_cursor_tick)
        self._cursor_timer.start()

        self._spinner_timer = QTimer(self)
        self._spinner_timer.setInterval(120)
        self._spinner_timer.timeout.connect(self._on_spinner_tick)

        self._build_ui()
        self.play_boot_sequence()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # RobCo terminal header banner
        banner = QFrame()
        banner.setObjectName("PipPanel")
        banner_layout = QVBoxLayout(banner)
        banner_layout.setContentsMargins(12, 8, 12, 8)
        banner_layout.setSpacing(2)

        self.banner_title = QLabel("ZETRO MAINFRAME // ARTIFICIAL INTELLIGENCE TERMINAL")
        self.banner_title.setObjectName("SectionBracket")
        banner_layout.addWidget(self.banner_title)

        self.banner_meta = QLabel(
            "CONNECTION: ESTABLISHED   |   SECURITY LEVEL: AUTHORIZED   |   MODE: CHAT"
        )
        self.banner_meta.setObjectName("HeaderSubtitle")
        banner_layout.addWidget(self.banner_meta)
        root.addWidget(banner)

        # Terminal log area
        term_frame = QFrame()
        term_frame.setObjectName("TerminalBox")
        term_layout = QVBoxLayout(term_frame)
        term_layout.setContentsMargins(8, 8, 8, 8)
        term_layout.setSpacing(4)

        self.output_view = QTextEdit()
        self.output_view.setReadOnly(True)
        self.output_view.setFrameShape(QFrame.Shape.NoFrame)
        term_layout.addWidget(self.output_view, stretch=1)

        self.loading_label = QLabel("")
        self.loading_label.setObjectName("StatusWarn")
        self.loading_label.setVisible(False)
        term_layout.addWidget(self.loading_label)

        self.route_label = QLabel("ROUTE: STANDBY")
        self.route_label.setObjectName("HeaderSubtitle")
        term_layout.addWidget(self.route_label)

        self.stt_telemetry_label = QLabel("STT: STANDBY")
        self.stt_telemetry_label.setObjectName("HeaderSubtitle")
        term_layout.addWidget(self.stt_telemetry_label)

        root.addWidget(term_frame, stretch=1)

        # Voice control strip
        voice_frame = QFrame()
        voice_frame.setObjectName("PipPanel")
        voice_layout = QHBoxLayout(voice_frame)
        voice_layout.setContentsMargins(10, 6, 10, 6)
        voice_layout.setSpacing(8)

        self.mic_button = QPushButton("[ MIC ]")
        self.mic_button.clicked.connect(self.ptt_clicked.emit)
        voice_layout.addWidget(self.mic_button)

        self.listen_button = QPushButton("[ LISTEN: OFF ]")
        self.listen_button.clicked.connect(self.continuous_toggled.emit)
        voice_layout.addWidget(self.listen_button)

        self.stop_voice_button = QPushButton("[ STOP VOICE ]")
        self.stop_voice_button.setEnabled(False)
        self.stop_voice_button.clicked.connect(self.stop_speaking_clicked.emit)
        voice_layout.addWidget(self.stop_voice_button)

        self.mute_button = QPushButton("[ MUTE: OFF ]")
        self.mute_button.clicked.connect(self.mute_toggled.emit)
        voice_layout.addWidget(self.mute_button)

        self.waveform = WaveformBar(self._theme)
        voice_layout.addWidget(self.waveform)

        self.voice_status_label = QLabel("VOICE: STANDBY")
        self.voice_status_label.setObjectName("HeaderSubtitle")
        voice_layout.addWidget(self.voice_status_label, stretch=1)

        root.addWidget(voice_frame)

        # Command prompt bar
        prompt_frame = QFrame()
        prompt_frame.setObjectName("PipPanel")
        prompt_layout = QHBoxLayout(prompt_frame)
        prompt_layout.setContentsMargins(10, 8, 10, 8)
        prompt_layout.setSpacing(8)

        self.prompt_label = QLabel("USER@ZETRO:~$ █")
        self.prompt_label.setObjectName("PromptLabel")
        self.prompt_label.setMinimumWidth(145)
        prompt_layout.addWidget(self.prompt_label)

        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("ENTER COMMAND OR QUERY...")
        self.input_field.returnPressed.connect(self._on_execute)
        prompt_layout.addWidget(self.input_field, stretch=1)

        self.send_button = QPushButton("[ EXECUTE ]")
        self.send_button.clicked.connect(self._on_execute)
        prompt_layout.addWidget(self.send_button)

        self.clear_button = QPushButton("[ CLEAR ]")
        self.clear_button.clicked.connect(self.clear_requested.emit)
        prompt_layout.addWidget(self.clear_button)

        root.addWidget(prompt_frame)

    def apply_theme(self, theme: ThemeConfig) -> None:
        """Update theme configuration for terminal colors and animations."""
        self._theme = theme
        if hasattr(self, "waveform"):
            self.waveform.apply_theme(theme)

    def set_connection_meta(self, provider: str, model: str, healthy: bool = True) -> None:
        """Update the RobCo terminal header metadata."""
        conn = "ESTABLISHED" if healthy else "FAULT"
        self.banner_meta.setText(
            f"CONNECTION: {conn}   |   PROVIDER: {provider.upper()} ({model or 'UNSET'})   "
            "|   SECURITY LEVEL: AUTHORIZED"
        )

    def play_boot_sequence(self) -> None:
        """Write an authentic RobCo terminal initialization sequence."""
        self.output_view.clear()
        p = self._theme.get_palette()
        lines = [
            "ROBCO INDUSTRIES UNIFIED OPERATING SYSTEM",
            "COPYRIGHT 2075-2077 ROBCO INDUSTRIES",
            "ZETRO NEURAL INTERFACE v3.11 -- TERMINAL READY.",
            "------------------------------------------------------------",
        ]
        for line in lines:
            self._append_html(
                f'<div style="color:{p.muted};">{html.escape(line)}</div>'
            )

    def _append_html(self, snippet: str) -> None:
        cursor = self.output_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.output_view.setTextCursor(cursor)
        self.output_view.insertHtml(snippet + "<br>")
        self.output_view.ensureCursorVisible()

    def append_user_message(self, text: str) -> None:
        """Display a user command line entry."""
        p = self._theme.get_palette()
        escaped = html.escape(text).replace("\n", "<br>")
        self._append_html(
            f'<div style="color:{p.highlight}; font-weight:bold;">'
            f'USER@ZETRO:~$ {escaped}</div>'
        )

    def set_routing_reason(self, reason: str) -> None:
        """Display the latest routing decision reason in the terminal status strip."""
        self.route_label.setText(f"ROUTE: {reason}" if reason else "ROUTE: STANDBY")

    def set_stt_telemetry(self, summary: str) -> None:
        """Display real measured STT model, backend, latency, and correction status."""
        self.stt_telemetry_label.setText(summary)

    def append_ai_message(self, provider: str, model: str, text: str) -> None:
        """Display an AI response, optionally with retro typing animation."""
        p = self._theme.get_palette()
        header = f"ZETRO [{provider.upper()}:{model}] &gt;"
        self._append_html(
            f'<div style="color:{p.muted};">{header}</div>'
        )
        if self._theme.typing_animation_enabled and self._theme.crt_effects_enabled:
            self._start_typing(text)
        else:
            escaped = html.escape(text).replace("\n", "<br>")
            self._append_html(f'<div style="color:{p.primary};">{escaped}</div>')

    def append_system_message(self, text: str, is_error: bool = False) -> None:
        """Display a system notice or error in the terminal log."""
        p = self._theme.get_palette()
        color = p.error if is_error else p.warning
        prefix = "[FAULT]" if is_error else "[SYS]"
        escaped = html.escape(text).replace("\n", "<br>")
        self._append_html(
            f'<div style="color:{color};">{prefix} {escaped}</div>'
        )

    def _start_typing(self, text: str) -> None:
        self._typing_timer.stop()
        self._typing_buffer = text
        self._typing_pos = 0
        self._typing_timer.start()

    def _on_type_tick(self) -> None:
        if self._typing_pos >= len(self._typing_buffer):
            self._typing_timer.stop()
            cursor = self.output_view.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.insertText("\n\n")
            self.output_view.ensureCursorVisible()
            return

        chunk = self._typing_buffer[self._typing_pos : self._typing_pos + 6]
        self._typing_pos += 6
        cursor = self.output_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(chunk)
        self.output_view.ensureCursorVisible()

    def _on_cursor_tick(self) -> None:
        self._cursor_visible = not self._cursor_visible
        block = "█" if self._cursor_visible else " "
        self.prompt_label.setText(f"USER@ZETRO:~$ {block}")

    def _on_spinner_tick(self) -> None:
        self._spinner_index = (self._spinner_index + 1) % len(self._SPINNER_FRAMES)
        frame = self._SPINNER_FRAMES[self._spinner_index]
        self.loading_label.setText(f"[{frame}] PROCESSING NEURAL QUERY... PLEASE STAND BY")

    def _on_execute(self) -> None:
        text = self.input_field.text().strip()
        if not text:
            return
        self.input_field.clear()
        self.send_requested.emit(text)

    def set_busy(self, busy: bool) -> None:
        """Toggle retro loading animation and input lock during AI calls."""
        self.input_field.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        if busy:
            self._spinner_index = 0
            self.loading_label.setText("[|] PROCESSING NEURAL QUERY... PLEASE STAND BY")
            self.loading_label.setVisible(True)
            self._spinner_timer.start()
        else:
            self._spinner_timer.stop()
            self.loading_label.setVisible(False)
            self.input_field.setFocus()

    def clear_terminal(self) -> None:
        """Reset terminal output and re-run the boot banner."""
        self._typing_timer.stop()
        self.play_boot_sequence()


class StatusScreen(QWidget):
    """Pip-Boy-style system status and telemetry screen."""

    def __init__(
        self,
        settings: Settings,
        brain: ZetroBrain,
        start_time: float,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._brain = brain
        self._start_time = start_time
        self._snapshot: DiscoverySnapshot | None = None
        self._build_ui()
        self.refresh(settings)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QLabel("SYSTEM STATUS // PIP-BOY TELEMETRY")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.category_list = QListWidget()
        self.category_list.addItems(
            [
                "AI CORE & LINK",
                "MEMORY DATABASE",
                "LOCAL HARDWARE",
                "ACTIVE MODULES",
            ]
        )
        self.category_list.setMaximumWidth(230)
        self.category_list.currentRowChanged.connect(self._on_category_changed)
        splitter.addWidget(self.category_list)

        detail_frame = QFrame()
        detail_frame.setObjectName("PipPanel")
        detail_layout = QVBoxLayout(detail_frame)
        detail_layout.setContentsMargins(14, 12, 14, 12)
        detail_layout.setSpacing(8)

        self.detail_title = QLabel("AI CORE & LINK")
        self.detail_title.setObjectName("SectionBracket")
        detail_layout.addWidget(self.detail_title)

        self.detail_body = QTextEdit()
        self.detail_body.setReadOnly(True)
        self.detail_body.setFrameShape(QFrame.Shape.NoFrame)
        detail_layout.addWidget(self.detail_body, stretch=1)

        refresh_btn = QPushButton("[ REFRESH TELEMETRY ]")
        refresh_btn.clicked.connect(lambda: self.refresh(self._settings))
        detail_layout.addWidget(refresh_btn, alignment=Qt.AlignmentFlag.AlignRight)

        splitter.addWidget(detail_frame)
        splitter.setSizes([210, 750])
        root.addWidget(splitter, stretch=1)

        self.category_list.setCurrentRow(0)

    def refresh(
        self,
        settings: Settings,
        snapshot: DiscoverySnapshot | None = None,
    ) -> None:
        """Refresh telemetry data from current Settings, Brain, and Discovery."""
        self._settings = settings
        if snapshot is not None:
            self._snapshot = snapshot
        self._on_category_changed(max(0, self.category_list.currentRow()))

    def _on_category_changed(self, row: int) -> None:
        titles = [
            "AI CORE & LINK",
            "MEMORY DATABASE",
            "LOCAL HARDWARE",
            "ACTIVE MODULES",
        ]
        idx = max(0, min(row, len(titles) - 1))
        self.detail_title.setText(titles[idx])

        uptime_sec = int(max(0.0, time.monotonic() - self._start_time))
        mins, secs = divmod(uptime_sec, 60)
        hours, mins = divmod(mins, 60)

        if idx == 0:
            snap = self._snapshot
            if snap is None:
                gem_status = ConnectionStatus.CHECKING
                gem_model = self._settings.gemini_model or "Not set"
                oai_status = ConnectionStatus.CHECKING
                oai_model = self._settings.openai_model or "Not set"
                oll_status = ConnectionStatus.CHECKING
                oll_model = self._settings.ollama_model or "Not set"
                local_models_block = "- Checking local Ollama API..."
            else:
                gem_status = snap.gemini.status
                gem_model = snap.gemini.model or "Not available"
                oai_status = snap.openai.status
                oai_model = (
                    snap.openai.model
                    if snap.openai.status != ConnectionStatus.NOT_CONFIGURED
                    else "Not available"
                )
                oll_status = snap.ollama.status
                oll_model = snap.ollama.model or "Not available"
                if snap.ollama_models:
                    local_models_block = "\n".join(
                        f"- {m.name}" for m in snap.ollama_models
                    )
                else:
                    local_models_block = "- None detected"

            text = (
                "ZETRO AI CONTROL CENTER\n"
                "----------------------------------------\n"
                f"ACTIVE PROVIDER : {self._brain.active_provider_name.upper()}\n"
                f"ACTIVE MODEL    : {self._brain.active_model_name or 'Not available'}\n"
                f"SESSION UPTIME  : {hours:02d}:{mins:02d}:{secs:02d}\n\n"
                "GEMINI\n"
                f"STATUS: {gem_status}\n"
                f"MODEL: {gem_model}\n\n"
                "OPENAI\n"
                f"STATUS: {oai_status}\n"
                f"MODEL: {oai_model}\n\n"
                "OLLAMA\n"
                f"STATUS: {oll_status}\n"
                f"MODEL: {oll_model}\n\n"
                "INSTALLED LOCAL MODELS:\n"
                f"{local_models_block}\n"
            )
        elif idx == 1:
            mem = self._brain.memory_manager
            if mem is None:
                text = "MEMORY SUBSYSTEM  : OFFLINE\n"
            else:
                mem_count = len(mem.list_memories(limit=500))
                hist_count = len(mem.get_recent_history(limit=500))
                exists = "ONLINE" if mem.db_path.is_file() else "INITIALIZING"
                text = (
                    f"DATABASE STATUS   : {exists}\n"
                    f"DATABASE ENGINE   : SQLITE3 (LOCAL)\n"
                    f"STORAGE PATH      : {mem.db_path}\n"
                    f"SAVED MEMORIES    : {mem_count} RECORDS\n"
                    f"ARCHIVED TURNS    : {hist_count} ENTRIES\n"
                    f"SECRET FILTER     : [ENABLED]\n"
                )
        elif idx == 2:
            text = (
                f"OPERATING SYSTEM  : {platform.system()} {platform.release()}\n"
                f"ARCHITECTURE      : {platform.machine()}\n"
                f"PYTHON RUNTIME    : {sys.version.split()[0]}\n"
                f"TERMINAL UNIT     : ZTRO-01\n"
                f"SYSTEM UPTIME     : {hours:02d}:{mins:02d}:{secs:02d}\n"
            )
        else:
            text = (
                "GEMINI_CLOUD_LINK : [READY]\n"
                "OPENAI_CLOUD_LINK : [READY]\n"
                "OLLAMA_LOCAL_CORE : [READY]\n"
                "SQLITE_MEMORY     : [ACTIVE]\n"
                "SECURITY_GATE     : [ENFORCED]\n"
                "DESKTOP_CONTROL   : [LOCKED - PHASE 4]\n"
                "BROWSER_CONTROL   : [LOCKED - PHASE 4]\n"
            )

        self.detail_body.setPlainText(text)


class MemoryScreen(QWidget):
    """Pip-Boy archived computer records screen backed by MemoryManager."""

    status_message = Signal(str, bool)

    def __init__(self, memory_manager: MemoryManager | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._memory = memory_manager
        self._records_cache = []
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QLabel("MEMORY ARCHIVE // LOCAL SQLITE RECORDS")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        # Search bar
        search_row = QHBoxLayout()
        search_row.addWidget(QLabel("SEARCH ARCHIVE >"))
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Filter memories by keyword...")
        self.search_input.textChanged.connect(self._apply_filter)
        search_row.addWidget(self.search_input, stretch=1)
        root.addLayout(search_row)

        # Two-column archive view
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.memory_list = QListWidget()
        self.memory_list.currentRowChanged.connect(self._on_selected_changed)
        splitter.addWidget(self.memory_list)

        inspector = QFrame()
        inspector.setObjectName("PipPanel")
        insp_layout = QVBoxLayout(inspector)
        insp_layout.setContentsMargins(12, 10, 12, 10)
        insp_layout.setSpacing(8)

        insp_title = QLabel("RECORD INSPECTOR")
        insp_title.setObjectName("SectionBracket")
        insp_layout.addWidget(insp_title)

        self.record_detail = QTextEdit()
        self.record_detail.setReadOnly(True)
        self.record_detail.setFrameShape(QFrame.Shape.NoFrame)
        insp_layout.addWidget(self.record_detail, stretch=1)

        self.delete_button = QPushButton("[ PURGE RECORD ]")
        self.delete_button.setObjectName("DangerButton")
        self.delete_button.clicked.connect(self._on_delete_memory)
        insp_layout.addWidget(self.delete_button, alignment=Qt.AlignmentFlag.AlignRight)

        splitter.addWidget(inspector)
        splitter.setSizes([380, 560])
        root.addWidget(splitter, stretch=1)

        # Add memory row
        add_frame = QFrame()
        add_frame.setObjectName("PipPanel")
        add_layout = QHBoxLayout(add_frame)
        add_layout.setContentsMargins(10, 8, 10, 8)
        add_layout.setSpacing(8)
        add_layout.addWidget(QLabel("NEW RECORD >"))
        self.add_input = QLineEdit()
        self.add_input.setPlaceholderText("Enter user fact or preference to archive...")
        self.add_input.returnPressed.connect(self._on_add_memory)
        add_layout.addWidget(self.add_input, stretch=1)

        self.add_button = QPushButton("[ ARCHIVE ]")
        self.add_button.clicked.connect(self._on_add_memory)
        add_layout.addWidget(self.add_button)
        root.addWidget(add_frame)

        if self._memory is None:
            self.add_input.setEnabled(False)
            self.add_button.setEnabled(False)
            self.delete_button.setEnabled(False)

    def refresh(self) -> None:
        """Reload all memories from SQLite and apply current search filter."""
        if self._memory is None:
            self._records_cache = []
        else:
            self._records_cache = self._memory.list_memories(limit=200)
        self._apply_filter(self.search_input.text())

    def _apply_filter(self, query: str) -> None:
        needle = query.strip().lower()
        self.memory_list.clear()
        for rec in self._records_cache:
            if needle and needle not in rec.content.lower() and needle not in rec.category.lower():
                continue
            item = QListWidgetItem(f"[{rec.id:03d}] {rec.content}")
            item.setData(Qt.ItemDataRole.UserRole, rec)
            self.memory_list.addItem(item)

        if self.memory_list.count() > 0:
            self.memory_list.setCurrentRow(0)
        else:
            self.record_detail.setPlainText("NO MATCHING RECORDS IN ARCHIVE.")

    def _on_selected_changed(self, row: int) -> None:
        item = self.memory_list.item(row)
        if item is None:
            self.record_detail.setPlainText("SELECT A RECORD TO INSPECT.")
            return
        rec = item.data(Qt.ItemDataRole.UserRole)
        self.record_detail.setPlainText(
            f"RECORD ID   : #{rec.id:03d}\n"
            f"CATEGORY    : {rec.category.upper()}\n"
            f"CREATED AT  : {rec.created_at}\n"
            f"UPDATED AT  : {rec.updated_at}\n"
            f"----------------------------------------\n"
            f"{rec.content}"
        )

    def _on_add_memory(self) -> None:
        if self._memory is None:
            return
        text = self.add_input.text().strip()
        if not text:
            return
        try:
            record, created = self._memory.save_memory(text)
            self.add_input.clear()
            self.refresh()
            msg = (
                f"ARCHIVED RECORD #{record.id:03d}"
                if created
                else f"RECORD #{record.id:03d} ALREADY EXISTS (REFRESHED)"
            )
            self.status_message.emit(msg, False)
        except ValueError as exc:
            QMessageBox.warning(self, "ARCHIVE REFUSED", str(exc))
            self.status_message.emit(str(exc), True)

    def _on_delete_memory(self) -> None:
        if self._memory is None:
            return
        item = self.memory_list.currentItem()
        if item is None:
            QMessageBox.information(self, "PURGE RECORD", "Select a memory record first.")
            return
        rec = item.data(Qt.ItemDataRole.UserRole)
        confirm = QMessageBox.question(
            self,
            "CONFIRM PURGE",
            f"Permanently delete archive record #{rec.id:03d}?\n\n{rec.content}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            if self._memory.delete_memory(rec.id):
                self.refresh()
                self.status_message.emit(f"PURGED RECORD #{rec.id:03d}", False)


class ModulesScreen(QWidget):
    """Pip-Boy AI subsystems and capabilities overview screen."""

    _MODULES: tuple[tuple[str, str, str], ...] = (
        ("GEMINI_CLOUD_LINK", "ONLINE / STANDBY", "Google GenAI SDK provider with bounded 3-attempt exponential backoff."),
        ("OPENAI_CLOUD_LINK", "ONLINE / STANDBY", "Official OpenAI Python SDK using the Responses API."),
        ("OLLAMA_LOCAL_CORE", "LOCAL READY", "Local HTTP LLM integration via Python standard library urllib."),
        ("SQLITE_MEMORY_BANK", "ACTIVE", "Local persistent SQLite storage for facts, preferences, and chat logs."),
        ("SECURITY_GATE", "ENFORCED", "Secret filtering, parameterized SQL, and confirmation prompts."),
        ("DESKTOP_AUTOMATION", "LOCKED (PHASE 4)", "PyAutoGUI / Windows control disabled in current phase."),
        ("BROWSER_AUTOMATION", "LOCKED (PHASE 4)", "Playwright web automation disabled in current phase."),
    )

    def __init__(
        self,
        router: AIRouter | None = None,
        tool_registry=None,
        permission_manager: PermissionManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._router = router
        self._tool_registry = tool_registry
        self._permissions = permission_manager
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QLabel("SUBSYSTEM MODULES // ZTRO-01 REGISTRY")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.module_list = QListWidget()
        for name, state, _ in self._MODULES:
            self.module_list.addItem(f"{name}  [{state}]")
        self.module_list.currentRowChanged.connect(self._on_selected)
        splitter.addWidget(self.module_list)

        detail_frame = QFrame()
        detail_frame.setObjectName("PipPanel")
        detail_layout = QVBoxLayout(detail_frame)
        detail_layout.setContentsMargins(14, 12, 14, 12)
        self.module_detail = QTextEdit()
        self.module_detail.setReadOnly(True)
        self.module_detail.setFrameShape(QFrame.Shape.NoFrame)
        detail_layout.addWidget(self.module_detail)
        splitter.addWidget(detail_frame)
        splitter.setSizes([380, 560])
        root.addWidget(splitter, stretch=1)

        cap_header_row = QHBoxLayout()
        cap_label = QLabel("UNIVERSAL TOOL & PROVIDER CAPABILITY INSPECTOR")
        cap_label.setObjectName("SectionBracket")
        self.refresh_caps_button = QPushButton("[ REFRESH CAPABILITIES ]")
        self.refresh_caps_button.clicked.connect(lambda: self.refresh_capabilities())
        cap_header_row.addWidget(cap_label)
        cap_header_row.addStretch()
        cap_header_row.addWidget(self.refresh_caps_button)
        root.addLayout(cap_header_row)

        self.capability_view = QTextEdit()
        self.capability_view.setReadOnly(True)
        self.capability_view.setMaximumHeight(200)
        root.addWidget(self.capability_view)

        self.module_list.setCurrentRow(0)
        self.refresh_capabilities()

    def refresh_capabilities(
        self,
        router: AIRouter | None = None,
        tool_registry=None,
        permission_manager: PermissionManager | None = None,
    ) -> None:
        if router is not None:
            self._router = router
        if tool_registry is not None:
            self._tool_registry = tool_registry
        if permission_manager is not None:
            self._permissions = permission_manager
        if self._router is None or self._tool_registry is None or self._permissions is None:
            self.capability_view.setPlainText(
                "Capability inspector awaiting active AIRouter, ToolRegistry, and PermissionManager."
            )
            return
        report = inspect_provider_capabilities(
            self._router, self._tool_registry, self._permissions
        )
        self.capability_view.setPlainText(report.format_report())

    def _on_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._MODULES):
            return
        name, state, desc = self._MODULES[row]
        self.module_detail.setPlainText(
            f"MODULE ID   : {name}\n"
            f"STATUS      : {state}\n"
            f"----------------------------------------\n"
            f"{desc}"
        )


class CloudProviderCard(QFrame):
    """Password-masked API key & status card for a single cloud AI provider."""

    save_requested = Signal(str, str)
    remove_requested = Signal(str)
    test_requested = Signal(str, str)
    enabled_toggled = Signal(str, bool)

    def __init__(
        self,
        provider_id: str,
        display_name: str,
        implemented: bool = True,
        default_models: tuple[str, ...] = (),
        default_endpoint: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.provider_id = provider_id
        self.implemented = implemented
        self.default_models = default_models
        self.setObjectName("PipPanel")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        self.enabled_checkbox = QCheckBox(display_name)
        self.enabled_checkbox.setChecked(implemented)
        self.enabled_checkbox.toggled.connect(
            lambda checked: self.enabled_toggled.emit(self.provider_id, checked)
        )
        top_row.addWidget(self.enabled_checkbox)
        top_row.addStretch()

        self.masked_indicator = QLabel("NOT CONFIGURED")
        self.masked_indicator.setObjectName("HeaderSubtitle")
        top_row.addWidget(self.masked_indicator)

        self.status_label = QLabel(
            ConnectionStatus.NOT_CONFIGURED if implemented else "FUTURE-READY (NOT IMPLEMENTED)"
        )
        self.status_label.setObjectName("StatusWarn")
        top_row.addWidget(self.status_label)
        layout.addLayout(top_row)

        key_row = QHBoxLayout()
        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_input.setPlaceholderText("Enter API key (saved only to OS Credential Manager)")
        self.key_input.returnPressed.connect(self._emit_save)
        key_row.addWidget(self.key_input, stretch=1)

        self.save_button = QPushButton("[ SAVE API KEY ]")
        self.save_button.clicked.connect(self._emit_save)
        self.replace_button = QPushButton("[ REPLACE API KEY ]")
        self.replace_button.clicked.connect(self._emit_save)
        self.remove_button = QPushButton("[ REMOVE API KEY ]")
        self.remove_button.setObjectName("DangerButton")
        self.remove_button.clicked.connect(lambda: self.remove_requested.emit(self.provider_id))
        key_row.addWidget(self.save_button)
        key_row.addWidget(self.replace_button)
        key_row.addWidget(self.remove_button)
        layout.addLayout(key_row)

        meta_row = QHBoxLayout()
        meta_row.addWidget(QLabel("MODEL:"))
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        for m in default_models:
            self.model_combo.addItem(m)
        meta_row.addWidget(self.model_combo, stretch=1)

        meta_row.addWidget(QLabel("ENDPOINT:"))
        self.endpoint_input = QLineEdit(default_endpoint)
        self.endpoint_input.setPlaceholderText("Optional API endpoint")
        meta_row.addWidget(self.endpoint_input, stretch=1)

        self.test_button = QPushButton("[ TEST CONNECTION ]")
        if not implemented:
            self.test_button.setEnabled(False)
            self.test_button.setToolTip("Adapter not yet implemented.")
        self.test_button.clicked.connect(
            lambda: self.test_requested.emit(
                self.provider_id, self.model_combo.currentText().strip()
            )
        )
        meta_row.addWidget(self.test_button)
        layout.addLayout(meta_row)

    def _emit_save(self) -> None:
        raw = self.key_input.text().strip()
        if raw:
            self.save_requested.emit(self.provider_id, raw)
        else:
            self.key_input.setPlaceholderText("Paste your API key here first, then save")
            self.key_input.setFocus()

    def set_key_saved_state(
        self,
        saved: bool,
        source: str = "none",
        clear_input: bool = True,
    ) -> None:
        if clear_input:
            self.key_input.clear()
        if saved:
            src_note = "OS STORE" if source == "keyring" else ".ENV"
            self.masked_indicator.setText(f"API KEY SAVED •••••••• ({src_note})")
            if self.implemented and self.status_label.text() == ConnectionStatus.NOT_CONFIGURED:
                self.set_connection_status(ConnectionStatus.KEY_SAVED)
        else:
            self.masked_indicator.setText("NOT CONFIGURED")
            if self.implemented:
                self.set_connection_status(ConnectionStatus.NOT_CONFIGURED)

    def set_connection_status(self, status_text: str, detail: str = "") -> None:
        self.status_label.setText(status_text)
        if detail:
            self.status_label.setToolTip(detail)
        if status_text == ConnectionStatus.CONNECTED:
            obj_name = "StatusOk"
        elif status_text in (
            ConnectionStatus.CHECKING,
            ConnectionStatus.NOT_CONFIGURED,
            ConnectionStatus.KEY_SAVED,
            ConnectionStatus.MODEL_NOT_INSTALLED,
            ConnectionStatus.NO_LOCAL_MODELS,
        ) or not self.implemented:
            obj_name = "StatusWarn"
        else:
            obj_name = "StatusErr"
        if self.status_label.objectName() != obj_name:
            self.status_label.setObjectName(obj_name)
            self.status_label.style().unpolish(self.status_label)
            self.status_label.style().polish(self.status_label)


class SettingsScreen(QWidget):
    """Pip-Boy terminal configuration screen (never exposes API keys)."""

    settings_applied = Signal(object, object, object)  # (Settings, ThemeConfig, VoiceSettings)
    permissions_changed = Signal()
    credential_updated = Signal(str)
    connection_test_requested = Signal(str, str)
    config_reloaded = Signal()

    def __init__(
        self,
        settings: Settings,
        theme: ThemeConfig,
        voice_settings: VoiceSettings | None = None,
        permission_manager: PermissionManager | None = None,
        credential_manager: CredentialManager | None = None,
        config_manager: ConfigManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._theme = theme
        self._voice = voice_settings if voice_settings is not None else VoiceSettings()
        self._permissions = permission_manager
        self._credentials = credential_manager if credential_manager is not None else CredentialManager()
        self._config_manager = config_manager
        self._provider_cards: dict[str, CloudProviderCard] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        header = QLabel("TERMINAL CONFIGURATION // ZTRO-01")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        panel = QFrame()
        panel.setObjectName("PipPanel")
        form = QFormLayout(panel)
        form.setContentsMargins(16, 14, 16, 14)
        form.setSpacing(10)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["auto", "gemini", "openai", "groq", "ollama"])
        alias_map = {"cloud": "openai", "local": "ollama"}
        mode = alias_map.get(self._settings.provider.lower(), self._settings.provider.lower())
        idx = self.provider_combo.findText(mode)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        form.addRow("AI PROVIDER:", self.provider_combo)

        self.free_mode_checkbox = QCheckBox("FREE MODE ONLY (block paid models & paid fallbacks)")
        self.free_mode_checkbox.setChecked(self._settings.free_mode_only)
        form.addRow("COST GUARD:", self.free_mode_checkbox)

        self.gemini_model_input = QLineEdit(self._settings.gemini_model)
        self.gemini_model_input.setPlaceholderText("e.g. gemini-2.5-flash")
        form.addRow("GEMINI MODEL:", self.gemini_model_input)

        self.openai_model_input = QLineEdit(self._settings.openai_model)
        form.addRow("OPENAI MODEL:", self.openai_model_input)

        self.groq_model_input = QLineEdit(self._settings.groq_model)
        self.groq_model_input.setPlaceholderText("e.g. llama-3.3-70b-versatile")
        form.addRow("GROQ MODEL:", self.groq_model_input)

        self.ollama_model_input = QLineEdit(self._settings.ollama_model)
        form.addRow("OLLAMA MODEL:", self.ollama_model_input)

        cloud_header = QLabel("CLOUD AI PROVIDERS // USER-OWNED API KEYS")
        cloud_header.setObjectName("PanelHeader")
        form.addRow(cloud_header)

        cloud_defs: tuple[tuple[str, str, bool, tuple[str, ...], str], ...] = (
            ("gemini", "Gemini", True, ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite"), ""),
            ("openai", "OpenAI", True, ("gpt-4o-mini", "gpt-4.1-mini", "gpt-5.5"), "https://api.openai.com/v1"),
            ("groq", "Groq", True, ("llama-3.3-70b-versatile", "llama-3.1-8b-instant", "qwen/qwen3-32b"), "https://api.groq.com/openai/v1"),
            ("openrouter", "OpenRouter (Future-Ready)", False, ("openrouter/auto",), "https://openrouter.ai/api/v1"),
            ("deepseek", "DeepSeek (Future-Ready)", False, ("deepseek-chat",), "https://api.deepseek.com"),
            ("glm", "GLM (Future-Ready)", False, ("glm-4",), "https://open.bigmodel.cn/api/paas/v4"),
            ("cohere", "Cohere (Future-Ready)", False, ("command-r-plus",), "https://api.cohere.com/v2"),
        )
        for pid, dname, impl, models, endpoint in cloud_defs:
            card = CloudProviderCard(
                provider_id=pid,
                display_name=dname,
                implemented=impl,
                default_models=models,
                default_endpoint=endpoint,
            )
            card.save_requested.connect(self._on_save_provider_key)
            card.remove_requested.connect(self._on_remove_provider_key)
            card.test_requested.connect(self._on_test_provider_connection)
            card.enabled_toggled.connect(self._on_provider_enabled_toggled)
            if pid in ("gemini", "openai", "groq"):
                card.model_combo.currentTextChanged.connect(
                    lambda txt, p=pid: self._on_card_model_changed(p, txt)
                )
            self._provider_cards[pid] = card
            form.addRow(card)
        self.gemini_model_input.textChanged.connect(
            lambda txt: self._on_top_model_changed("gemini", txt)
        )
        self.openai_model_input.textChanged.connect(
            lambda txt: self._on_top_model_changed("openai", txt)
        )
        self.groq_model_input.textChanged.connect(
            lambda txt: self._on_top_model_changed("groq", txt)
        )
        self.refresh_cloud_provider_cards()

        self.theme_combo = QComboBox()
        self.theme_combo.addItems(["phosphor_green", "amber_crt", "vault_blue"])
        t_idx = self.theme_combo.findText(self._theme.preset)
        if t_idx >= 0:
            self.theme_combo.setCurrentIndex(t_idx)
        form.addRow("CRT THEME:", self.theme_combo)

        self.brightness_slider = QSlider(Qt.Orientation.Horizontal)
        self.brightness_slider.setRange(60, 120)
        self.brightness_slider.setValue(self._theme.brightness)
        form.addRow("BRIGHTNESS:", self.brightness_slider)

        self.scanline_slider = QSlider(Qt.Orientation.Horizontal)
        self.scanline_slider.setRange(0, 80)
        self.scanline_slider.setValue(self._theme.scanline_intensity)
        form.addRow("SCANLINE INTENSITY:", self.scanline_slider)

        self.crt_checkbox = QCheckBox("ENABLE CRT OVERLAY & SCANLINES")
        self.crt_checkbox.setChecked(self._theme.crt_effects_enabled)
        form.addRow("CRT EFFECTS:", self.crt_checkbox)

        self.flicker_checkbox = QCheckBox("ENABLE SUBTLE CRT FLICKER")
        self.flicker_checkbox.setChecked(self._theme.flicker_enabled)
        form.addRow("FLICKER:", self.flicker_checkbox)

        self.typing_checkbox = QCheckBox("ENABLE TERMINAL TYPING ANIMATION")
        self.typing_checkbox.setChecked(self._theme.typing_animation_enabled)
        form.addRow("TYPING FX:", self.typing_checkbox)

        self.sound_checkbox = QCheckBox("ENABLE RETRO TERMINAL BEEPS")
        self.sound_checkbox.setChecked(self._theme.sound_effects_enabled)
        form.addRow("AUDIO FX:", self.sound_checkbox)

        # Voice Assistant Settings
        self.voice_enabled_checkbox = QCheckBox("ENABLE LOCAL VOICE INPUT (FASTER-WHISPER)")
        self.voice_enabled_checkbox.setChecked(self._voice.voice_enabled)
        form.addRow("VOICE INPUT:", self.voice_enabled_checkbox)

        self.tts_enabled_checkbox = QCheckBox("ENABLE SPOKEN AI RESPONSES (LOCAL TTS)")
        self.tts_enabled_checkbox.setChecked(self._voice.tts_enabled)
        form.addRow("VOICE OUTPUT:", self.tts_enabled_checkbox)

        self.stt_model_combo = QComboBox()
        self.stt_model_combo.addItems(["base.en", "small.en", "tiny.en", "medium.en"])
        stt_idx = self.stt_model_combo.findText(self._voice.stt_model)
        if stt_idx >= 0:
            self.stt_model_combo.setCurrentIndex(stt_idx)
        form.addRow("WHISPER MODEL:", self.stt_model_combo)

        self.perf_mode_combo = QComboBox()
        self.perf_mode_combo.addItems(["auto", "fast", "balanced", "accuracy"])
        pm_idx = self.perf_mode_combo.findText(self._voice.performance_mode)
        if pm_idx >= 0:
            self.perf_mode_combo.setCurrentIndex(pm_idx)
        form.addRow("PERFORMANCE MODE:", self.perf_mode_combo)

        self.mic_combo = QComboBox()
        self.mic_combo.addItem("System Default")
        for mic in list_microphones():
            self.mic_combo.addItem(mic.name)
        if self._voice.microphone_device:
            mic_idx = self.mic_combo.findText(self._voice.microphone_device)
            if mic_idx >= 0:
                self.mic_combo.setCurrentIndex(mic_idx)
        form.addRow("MICROPHONE:", self.mic_combo)

        mic_test_row = QHBoxLayout()
        self.test_mic_button = QPushButton("[ TEST MIC ]")
        self.test_mic_button.clicked.connect(self._on_test_mic)
        self.mic_test_label = QLabel("Click to calibrate room noise floor")
        self.mic_test_label.setObjectName("HeaderSubtitle")
        mic_test_row.addWidget(self.test_mic_button)
        mic_test_row.addWidget(self.mic_test_label, stretch=1)
        form.addRow("MIC CALIBRATION:", mic_test_row)

        self.sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_slider.setRange(2, 50)  # 0.002 .. 0.050
        self.sensitivity_slider.setValue(int(round(self._voice.input_sensitivity * 1000)))
        form.addRow("INPUT SENSITIVITY:", self.sensitivity_slider)

        self.noise_suppression_checkbox = QCheckBox("ENABLE NOISE SUPPRESSION")
        self.noise_suppression_checkbox.setChecked(self._voice.noise_suppression_enabled)
        form.addRow("NOISE FILTER:", self.noise_suppression_checkbox)

        self.context_correction_checkbox = QCheckBox("ENABLE CONTEXT-AWARE CORRECTION")
        self.context_correction_checkbox.setChecked(self._voice.context_correction_enabled)
        form.addRow("CONTEXT CORRECT:", self.context_correction_checkbox)

        self.transcript_preview_checkbox = QCheckBox("PREVIEW TRANSCRIPT IN INPUT BAR")
        self.transcript_preview_checkbox.setChecked(self._voice.transcript_preview_enabled)
        form.addRow("TRANSCRIPT PREVIEW:", self.transcript_preview_checkbox)

        self.confidence_slider = QSlider(Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(-150, -20)  # -1.50 .. -0.20
        self.confidence_slider.setValue(int(round(self._voice.confidence_threshold * 100)))
        form.addRow("CONFIDENCE THRESHOLD:", self.confidence_slider)

        self.vocab_input = QLineEdit(", ".join(self._voice.custom_vocabulary))
        self.vocab_input.setPlaceholderText("Comma-separated custom terms (e.g. FastAPI, CUDA)")
        form.addRow("CUSTOM VOCABULARY:", self.vocab_input)

        self.tts_voice_combo = QComboBox()
        available_voices = LocalTTS().list_voices()
        if available_voices:
            self.tts_voice_combo.addItems(available_voices)
            v_idx = self.tts_voice_combo.findText(self._voice.tts_voice)
            if v_idx >= 0:
                self.tts_voice_combo.setCurrentIndex(v_idx)
        else:
            self.tts_voice_combo.addItem(self._voice.tts_voice)
        form.addRow("TTS VOICE:", self.tts_voice_combo)

        self.speech_speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speech_speed_slider.setRange(60, 160)
        self.speech_speed_slider.setValue(int(self._voice.speech_speed * 100))
        form.addRow("SPEECH SPEED:", self.speech_speed_slider)

        self.speech_volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.speech_volume_slider.setRange(0, 100)
        self.speech_volume_slider.setValue(int(self._voice.speech_volume * 100))
        form.addRow("SPEECH VOLUME:", self.speech_volume_slider)

        perm_header = QLabel("PERMISSION CONTROL CENTER")
        perm_header.setObjectName("PanelHeader")
        form.addRow(perm_header)

        self.perm_mode_combo = QComboBox()
        for mode_id in PermissionMode.ALL_MODES:
            self.perm_mode_combo.addItem(
                PermissionMode.DISPLAY_LABELS.get(mode_id, mode_id),
                userData=mode_id,
            )
        self.perm_mode_combo.currentTextChanged.connect(self._on_perm_mode_changed)
        form.addRow("PERMISSION MODE:", self.perm_mode_combo)

        self.perm_mode_desc = QLabel("")
        self.perm_mode_desc.setWordWrap(True)
        self.perm_mode_desc.setObjectName("HeaderSubtitle")
        form.addRow("MODE POLICY:", self.perm_mode_desc)

        self.discovered_drives_list = QListWidget()
        self.discovered_drives_list.setMaximumHeight(110)
        form.addRow("DISCOVERED DRIVES:", self.discovered_drives_list)

        self.refresh_drives_button = QPushButton("[ REFRESH DRIVES ]")
        self.refresh_drives_button.clicked.connect(self._on_refresh_drives)
        os_note = QLabel(
            "OS SECURITY: ZETRO USES CURRENT LOGGED-IN USER PERMISSIONS AND CANNOT OVERRIDE OS SECURITY."
        )
        os_note.setWordWrap(True)
        os_note.setObjectName("HeaderSubtitle")
        drive_row = QHBoxLayout()
        drive_row.addWidget(self.refresh_drives_button)
        drive_row.addWidget(os_note, stretch=1)
        form.addRow("GLOBAL SCOPE:", drive_row)

        self.approved_dirs_list = QListWidget()
        self.approved_dirs_list.setMaximumHeight(110)
        form.addRow("APPROVED DIRECTORIES:", self.approved_dirs_list)

        dir_btn_row = QHBoxLayout()
        self.add_dir_button = QPushButton("[ ADD DIRECTORY ]")
        self.add_dir_button.clicked.connect(self._on_add_directory)
        self.remove_dir_button = QPushButton("[ REMOVE DIRECTORY ]")
        self.remove_dir_button.clicked.connect(self._on_remove_directory)
        self.revoke_button = QPushButton("[ EMERGENCY REVOKE / RESET ]")
        self.revoke_button.clicked.connect(self._on_emergency_revoke)
        dir_btn_row.addWidget(self.add_dir_button)
        dir_btn_row.addWidget(self.remove_dir_button)
        dir_btn_row.addWidget(self.revoke_button)
        dir_btn_row.addStretch(1)
        form.addRow("DIRECTORY CONTROLS:", dir_btn_row)

        self.perm_log_view = QTextEdit()
        self.perm_log_view.setReadOnly(True)
        self.perm_log_view.setMaximumHeight(140)
        form.addRow("PERMISSION ACTIVITY LOG:", self.perm_log_view)

        self.refresh_permissions_ui()

        scroll.setWidget(panel)
        root.addWidget(scroll, stretch=1)

        note = QLabel(
            "SECURITY NOTICE: API KEYS ARE STORED IN OS CREDENTIAL MANAGER (OR LEGACY .ENV), NEVER IN CONFIG.JSON."
        )
        note.setObjectName("HeaderSubtitle")
        root.addWidget(note)

        self.config_info_label = QLabel("")
        self.config_info_label.setObjectName("HeaderSubtitle")
        self.config_info_label.setWordWrap(True)
        root.addWidget(self.config_info_label)

        btn_bar = QHBoxLayout()
        self.validate_cfg_button = QPushButton("[ VALIDATE ]")
        self.validate_cfg_button.clicked.connect(self._on_validate_config)
        self.refresh_cfg_button = QPushButton("[ REFRESH ]")
        self.refresh_cfg_button.clicked.connect(self._on_refresh_config)
        self.export_cfg_button = QPushButton("[ EXPORT SETTINGS ]")
        self.export_cfg_button.clicked.connect(self._on_export_config)
        self.import_cfg_button = QPushButton("[ IMPORT SETTINGS ]")
        self.import_cfg_button.clicked.connect(self._on_import_config)
        self.reset_cfg_button = QPushButton("[ RESET TO DEFAULT ]")
        self.reset_cfg_button.setObjectName("DangerButton")
        self.reset_cfg_button.clicked.connect(self._on_reset_config)
        apply_btn = QPushButton("[ APPLY CONFIGURATION ]")
        apply_btn.clicked.connect(self._on_apply)

        btn_bar.addWidget(self.validate_cfg_button)
        btn_bar.addWidget(self.refresh_cfg_button)
        btn_bar.addWidget(self.export_cfg_button)
        btn_bar.addWidget(self.import_cfg_button)
        btn_bar.addWidget(self.reset_cfg_button)
        btn_bar.addStretch(1)
        btn_bar.addWidget(apply_btn)
        root.addLayout(btn_bar)
        self.refresh_config_info()

    def sync_credentials_only(
        self,
        settings: Settings,
        preserve_unsaved_keys: bool = True,
    ) -> None:
        """Sync API key fields and card indicators without overwriting unsaved form edits."""
        self._settings = replace(
            self._settings,
            gemini_api_key=settings.gemini_api_key,
            openai_api_key=settings.openai_api_key,
            groq_api_key=settings.groq_api_key,
        )
        self.refresh_cloud_provider_cards(clear_inputs=not preserve_unsaved_keys)

    def sync_from_settings(
        self,
        settings: Settings,
        preserve_unsaved_keys: bool = False,
    ) -> None:
        """Update form fields when provider or model changes from the main bar."""
        self._settings = settings
        alias_map = {"cloud": "openai", "local": "ollama"}
        mode = alias_map.get(settings.provider.lower(), settings.provider.lower())
        idx = self.provider_combo.findText(mode)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        self.gemini_model_input.setText(settings.gemini_model)
        self.openai_model_input.setText(settings.openai_model)
        self.groq_model_input.setText(settings.groq_model)
        self.ollama_model_input.setText(settings.ollama_model)
        self.free_mode_checkbox.setChecked(settings.free_mode_only)
        self.refresh_cloud_provider_cards(clear_inputs=not preserve_unsaved_keys)
        self.refresh_config_info()

    def refresh_config_info(self) -> None:
        if self._config_manager is None:
            self.config_info_label.setText(
                f"ACTIVE: {self._settings.provider.upper()} | STORAGE: IN-MEMORY"
            )
            return
        last_saved = self._config_manager.last_saved_at or "not yet saved"
        self.config_info_label.setText(
            f"STORAGE: {self._config_manager.config_path} | "
            f"LAST SAVED: {last_saved} | "
            f"ACTIVE: {self._settings.provider.upper()}"
        )

    def _on_card_model_changed(self, provider_id: str, text: str) -> None:
        target_map = {
            "gemini": self.gemini_model_input,
            "openai": self.openai_model_input,
            "groq": self.groq_model_input,
        }
        line_edit = target_map.get(provider_id)
        if line_edit is not None and line_edit.text() != text:
            line_edit.blockSignals(True)
            line_edit.setText(text)
            line_edit.blockSignals(False)

    def _on_top_model_changed(self, provider_id: str, text: str) -> None:
        card = self._provider_cards.get(provider_id)
        if card is not None and card.model_combo.currentText() != text:
            card.model_combo.blockSignals(True)
            card.model_combo.setCurrentText(text)
            card.model_combo.blockSignals(False)

    def _on_validate_config(self) -> None:
        errs = (
            self._config_manager.validate()
            if self._config_manager is not None
            else self._settings.validate()
        )
        if errs:
            QMessageBox.warning(self, "CONFIGURATION VALIDATION", "\n".join(errs))
        else:
            QMessageBox.information(self, "CONFIGURATION VALIDATION", "All settings are valid.")

    def _on_refresh_config(self) -> None:
        if self._config_manager is not None:
            self._config_manager.reload()
            self.sync_from_settings(self._config_manager.to_settings())
            self.config_reloaded.emit()

    def _on_export_config(self) -> None:
        if self._config_manager is None:
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export ZETRO Settings (Secrets Excluded)", "zetro_config_export.json", "JSON (*.json)"
        )
        if not chosen:
            return
        self._config_manager.export_config(Path(chosen))
        QMessageBox.information(self, "EXPORT COMPLETE", f"Exported non-secret settings to:\n{chosen}")

    def _on_import_config(self) -> None:
        if self._config_manager is None:
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Import ZETRO Settings", "", "JSON (*.json)"
        )
        if not chosen:
            return
        reply = QMessageBox.question(
            self,
            "CONFIRM IMPORT",
            "Importing settings will overwrite current non-secret configuration. Continue?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            self._config_manager.import_config(Path(chosen))
            self.sync_from_settings(self._config_manager.to_settings())
            self.config_reloaded.emit()
        except Exception as exc:
            QMessageBox.warning(self, "IMPORT FAILED", str(exc))

    def _on_reset_config(self) -> None:
        if self._config_manager is None:
            return
        reply = QMessageBox.question(
            self,
            "CONFIRM RESET",
            "Reset all non-secret settings to defaults? (API keys in OS Credential Manager are kept.)",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._config_manager.reset_to_defaults()
        self.sync_from_settings(self._config_manager.to_settings())
        self.config_reloaded.emit()

    def refresh_cloud_provider_cards(self, clear_inputs: bool = False) -> None:
        """Refresh masked key indicators and model selections without displaying any key."""
        env_fallbacks = {
            "gemini": self._settings.gemini_api_key,
            "openai": self._settings.openai_api_key,
            "groq": self._settings.groq_api_key,
        }
        model_values = {
            "gemini": self._settings.gemini_model,
            "openai": self._settings.openai_model,
            "groq": self._settings.groq_model,
        }
        for pid, card in self._provider_cards.items():
            card.enabled_checkbox.blockSignals(True)
            card.enabled_checkbox.setChecked(
                card.implemented and pid not in self._settings.disabled_providers
            )
            card.enabled_checkbox.blockSignals(False)
            if pid in model_values and model_values[pid]:
                card.model_combo.blockSignals(True)
                card.model_combo.setCurrentText(model_values[pid])
                card.model_combo.blockSignals(False)
            try:
                src = self._credentials.credential_source(
                    pid, env_fallback=env_fallbacks.get(pid)
                )
                card.set_key_saved_state(src != "none", source=src, clear_input=clear_inputs)
            except SecureStorageError as exc:
                card.set_key_saved_state(False, source="none", clear_input=clear_inputs)
                card.set_connection_status(ConnectionStatus.SECURE_STORAGE_ERROR, str(exc))

    def pending_api_key(self, provider_id: str) -> str:
        """Return unsaved text currently typed into a provider card's API key field."""
        card = self._provider_cards.get(provider_id.lower())
        return card.key_input.text().strip() if card is not None else ""

    def set_provider_card_status(self, provider_id: str, status: ProviderStatus) -> None:
        card = self._provider_cards.get(provider_id.lower())
        if card is None:
            return
        card.set_connection_status(status.status, status.detail)
        if status.available_models:
            current = card.model_combo.currentText()
            merged: list[str] = []
            for m in (*status.available_models, *card.default_models):
                if m and m not in merged:
                    merged.append(m)
            card.model_combo.blockSignals(True)
            card.model_combo.clear()
            card.model_combo.addItems(merged)
            if current:
                card.model_combo.setCurrentText(current)
            card.model_combo.blockSignals(False)

    def _update_settings_key(self, provider_id: str, api_key: str | None) -> None:
        if provider_id == "gemini":
            self._settings = replace(self._settings, gemini_api_key=api_key)
        elif provider_id == "openai":
            self._settings = replace(self._settings, openai_api_key=api_key)
        elif provider_id == "groq":
            self._settings = replace(self._settings, groq_api_key=api_key)

    def _save_card_key(self, provider_id: str, api_key: str) -> bool:
        card = self._provider_cards.get(provider_id)
        try:
            self._credentials.save_credential(provider_id, api_key)
            saved_key = self._credentials.get_credential(provider_id)
            self._update_settings_key(provider_id, saved_key)
            if card is not None:
                card.set_key_saved_state(True, source="keyring", clear_input=True)
                card.set_connection_status(ConnectionStatus.KEY_SAVED)
            self.credential_updated.emit(provider_id)
            return True
        except CredentialValidationError as exc:
            if card is not None:
                card.key_input.setFocus()
                card.set_connection_status(ConnectionStatus.ERROR, str(exc))
            QMessageBox.warning(self, "INVALID API KEY FORMAT", str(exc))
            return False
        except SecureStorageError as exc:
            if card is not None:
                card.key_input.clear()
                card.set_connection_status(ConnectionStatus.SECURE_STORAGE_ERROR, str(exc))
            QMessageBox.critical(self, "SECURE STORAGE ERROR", str(exc))
            return False

    def _on_save_provider_key(self, provider_id: str, api_key: str) -> None:
        self._save_card_key(provider_id, api_key)

    def _on_remove_provider_key(self, provider_id: str) -> None:
        card = self._provider_cards.get(provider_id)
        env_var_map = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "groq": "GROQ_API_KEY",
        }
        env_var = env_var_map.get(provider_id)
        env_val = (os.getenv(env_var) or None) if env_var else None
        try:
            self._credentials.delete_credential(provider_id)
            self._update_settings_key(provider_id, env_val)
            if card is not None:
                card.set_key_saved_state(
                    bool(env_val),
                    source="env" if env_val else "none",
                    clear_input=True,
                )
            self.credential_updated.emit(provider_id)
        except SecureStorageError as exc:
            if card is not None:
                card.set_connection_status(ConnectionStatus.SECURE_STORAGE_ERROR, str(exc))
            QMessageBox.critical(self, "SECURE STORAGE ERROR", str(exc))

    def _on_test_provider_connection(self, provider_id: str, model_name: str) -> None:
        card = self._provider_cards.get(provider_id)
        if card is not None:
            pending_key = card.key_input.text().strip()
            if pending_key:
                if not self._save_card_key(provider_id, pending_key):
                    return
            card.set_connection_status(ConnectionStatus.CHECKING)
        self.connection_test_requested.emit(provider_id, model_name)

    def _on_provider_enabled_toggled(self, provider_id: str, enabled: bool) -> None:
        disabled = set(self._settings.disabled_providers)
        if enabled:
            disabled.discard(provider_id)
        else:
            disabled.add(provider_id)
        self._settings = replace(self._settings, disabled_providers=tuple(sorted(disabled)))

    def refresh_permissions_ui(self) -> None:
        """Refresh permission mode description, discovered drives, approved directories, and audit log."""
        raw_mode = self.perm_mode_combo.currentData() or self.perm_mode_combo.currentText()
        mode = PermissionMode.normalize(str(raw_mode))
        self.perm_mode_desc.setText(PermissionMode.DESCRIPTIONS.get(mode, ""))

        if self._permissions is None:
            for w in (
                self.perm_mode_combo,
                self.add_dir_button,
                self.remove_dir_button,
                self.revoke_button,
                self.refresh_drives_button,
            ):
                w.setEnabled(False)
            return

        self.perm_mode_combo.blockSignals(True)
        idx = self.perm_mode_combo.findData(self._permissions.mode)
        if idx < 0:
            idx = self.perm_mode_combo.findText(self._permissions.mode)
        if idx >= 0:
            self.perm_mode_combo.setCurrentIndex(idx)
        self.perm_mode_combo.blockSignals(False)
        self.perm_mode_desc.setText(PermissionMode.DESCRIPTIONS.get(self._permissions.mode, ""))

        self.discovered_drives_list.clear()
        if self._permissions.is_global_scope:
            self.refresh_drives_button.setEnabled(True)
            fs_idx = self._permissions.get_filesystem_index(refresh=False)
            for drv in fs_idx.drives:
                self.discovered_drives_list.addItem(
                    f"[{drv.status.upper()}] {drv.root} ({drv.drive_type}) — {drv.detail}"
                )
            for label, folder in fs_idx.user_folders.items():
                self.discovered_drives_list.addItem(f"[USER FOLDER] {label}: {folder}")
        else:
            self.refresh_drives_button.setEnabled(False)
            self.discovered_drives_list.addItem(
                "Allowlist mode active. Switch to FULL CONTROL — GLOBAL FILESYSTEM ACCESS to view all drives."
            )

        self.approved_dirs_list.clear()
        for d in self._permissions.allowed_dirs:
            self.approved_dirs_list.addItem(str(d))

        entries = self._permissions.get_activity_log(limit=30)
        lines = [
            f"{e.timestamp} | {e.operation:12s} | {e.decision:16s} | {e.path} | {e.result}"
            for e in entries
        ]
        self.perm_log_view.setPlainText("\n".join(lines) if lines else "No permission events recorded yet.")

    def _on_refresh_drives(self) -> None:
        if self._permissions is None:
            return
        self._permissions.refresh_filesystem_index()
        self.refresh_permissions_ui()

    def _on_perm_mode_changed(self, mode: str) -> None:
        if self._permissions is None:
            return
        self._permissions.set_mode(mode)
        self.refresh_permissions_ui()
        self.permissions_changed.emit()

    def _on_add_directory(self) -> None:
        if self._permissions is None:
            return
        chosen = QFileDialog.getExistingDirectory(self, "Select Approved Directory")
        if not chosen:
            return
        try:
            self._permissions.add_directory(Path(chosen))
            self.refresh_permissions_ui()
            self.permissions_changed.emit()
        except PermissionErrorDetail as exc:
            QMessageBox.warning(self, "DIRECTORY BLOCKED", str(exc))

    def _on_remove_directory(self) -> None:
        if self._permissions is None:
            return
        item = self.approved_dirs_list.currentItem()
        if item is None:
            return
        self._permissions.remove_directory(Path(item.text()))
        self.refresh_permissions_ui()
        self.permissions_changed.emit()

    def _on_emergency_revoke(self) -> None:
        if self._permissions is None:
            return
        self._permissions.emergency_revoke()
        self.refresh_permissions_ui()
        self.permissions_changed.emit()

    def _on_test_mic(self) -> None:
        """Capture a brief sample to measure microphone noise floor & clipping."""
        dev = "" if self.mic_combo.currentText() == "System Default" else self.mic_combo.currentText()
        try:
            stats = test_microphone_quality(device_name=dev, duration_s=1.0)
            rec_sens = float(stats["recommended_sensitivity"])
            self.sensitivity_slider.setValue(int(round(rec_sens * 1000)))
            clip_note = "CLIPPED!" if stats["clipped"] else "OK"
            self.mic_test_label.setText(
                f"RMS: {stats['rms']} | PEAK: {stats['peak']} ({clip_note}) | REC: {rec_sens}"
            )
        except AudioError as exc:
            self.mic_test_label.setText(str(exc))

    def _on_apply(self) -> None:
        # Save any API keys typed directly into provider cards before applying settings.
        for pid, card in self._provider_cards.items():
            raw_key = card.key_input.text().strip()
            if raw_key:
                if not self._save_card_key(pid, raw_key):
                    return

        gemini_card = self._provider_cards.get("gemini")
        gemini_model = (
            self.gemini_model_input.text().strip()
            or (gemini_card.model_combo.currentText().strip() if gemini_card is not None else "")
            or self._settings.gemini_model
        )
        new_settings = replace(
            self._settings,
            provider=self.provider_combo.currentText().strip().lower(),
            gemini_model=gemini_model,
            openai_model=self.openai_model_input.text().strip() or self._settings.openai_model,
            groq_model=self.groq_model_input.text().strip() or self._settings.groq_model,
            ollama_model=self.ollama_model_input.text().strip() or self._settings.ollama_model,
            free_mode_only=self.free_mode_checkbox.isChecked(),
        )
        new_theme = ThemeConfig(
            preset=self.theme_combo.currentText(),
            brightness=self.brightness_slider.value(),
            crt_effects_enabled=self.crt_checkbox.isChecked(),
            scanline_intensity=self.scanline_slider.value(),
            flicker_enabled=self.flicker_checkbox.isChecked(),
            typing_animation_enabled=self.typing_checkbox.isChecked(),
            sound_effects_enabled=self.sound_checkbox.isChecked(),
        )
        vocab_terms = tuple(
            t.strip() for t in self.vocab_input.text().split(",") if t.strip()
        )
        new_voice = VoiceSettings(
            voice_enabled=self.voice_enabled_checkbox.isChecked(),
            tts_enabled=self.tts_enabled_checkbox.isChecked(),
            stt_language=self._voice.stt_language,
            stt_model=self.stt_model_combo.currentText(),
            performance_mode=self.perf_mode_combo.currentText(),
            tts_voice=self.tts_voice_combo.currentText(),
            speech_speed=self.speech_speed_slider.value() / 100.0,
            speech_volume=self.speech_volume_slider.value() / 100.0,
            microphone_device=""
            if self.mic_combo.currentText() == "System Default"
            else self.mic_combo.currentText(),
            input_sensitivity=self.sensitivity_slider.value() / 1000.0,
            noise_suppression_enabled=self.noise_suppression_checkbox.isChecked(),
            context_correction_enabled=self.context_correction_checkbox.isChecked(),
            transcript_preview_enabled=self.transcript_preview_checkbox.isChecked(),
            confidence_threshold=self.confidence_slider.value() / 100.0,
            custom_vocabulary=vocab_terms,
            continuous_listening_enabled=self._voice.continuous_listening_enabled,
        )
        self._settings = new_settings
        self._theme = new_theme
        self._voice = new_voice
        self.settings_applied.emit(new_settings, new_theme, new_voice)
        self.refresh_config_info()
