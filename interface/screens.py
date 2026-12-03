"""Fallout-inspired Pip-Boy and RobCo Terminal screens for ZETRO."""

from __future__ import annotations

from dataclasses import replace
import html
import platform
import sys
import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import ConnectionStatus, DiscoverySnapshot
from interface.theme import ThemeConfig
from memory.manager import MemoryManager


class TerminalScreen(QWidget):
    """RobCo-style AI mainframe terminal screen."""

    send_requested = Signal(str)
    clear_requested = Signal()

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

        root.addWidget(term_frame, stretch=1)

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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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

        self.module_list.setCurrentRow(0)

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


class SettingsScreen(QWidget):
    """Pip-Boy terminal configuration screen (never exposes API keys)."""

    settings_applied = Signal(object, object)  # (Settings, ThemeConfig)

    def __init__(
        self,
        settings: Settings,
        theme: ThemeConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._theme = theme
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        header = QLabel("TERMINAL CONFIGURATION // ZTRO-01")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        panel = QFrame()
        panel.setObjectName("PipPanel")
        form = QFormLayout(panel)
        form.setContentsMargins(16, 14, 16, 14)
        form.setSpacing(10)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["auto", "gemini", "openai", "ollama"])
        alias_map = {"cloud": "openai", "local": "ollama"}
        mode = alias_map.get(self._settings.provider.lower(), self._settings.provider.lower())
        idx = self.provider_combo.findText(mode)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        form.addRow("AI PROVIDER:", self.provider_combo)

        self.gemini_model_input = QLineEdit(self._settings.gemini_model)
        self.gemini_model_input.setPlaceholderText("e.g. gemini-2.5-flash")
        form.addRow("GEMINI MODEL:", self.gemini_model_input)

        self.openai_model_input = QLineEdit(self._settings.openai_model)
        form.addRow("OPENAI MODEL:", self.openai_model_input)

        self.ollama_model_input = QLineEdit(self._settings.ollama_model)
        form.addRow("OLLAMA MODEL:", self.ollama_model_input)

        gemini_key_state = "CONFIGURED (.ENV)" if self._settings.has_gemini_key else "NOT CONFIGURED"
        openai_key_state = "CONFIGURED (.ENV)" if self._settings.has_openai_key else "NOT CONFIGURED"
        form.addRow("GEMINI API KEY:", QLabel(gemini_key_state))
        form.addRow("OPENAI API KEY:", QLabel(openai_key_state))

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

        root.addWidget(panel)

        note = QLabel(
            "SECURITY NOTICE: API KEYS ARE READ FROM .ENV ONLY AND NEVER DISPLAYED OR LOGGED."
        )
        note.setObjectName("HeaderSubtitle")
        root.addWidget(note)

        apply_btn = QPushButton("[ APPLY CONFIGURATION ]")
        apply_btn.clicked.connect(self._on_apply)
        root.addWidget(apply_btn, alignment=Qt.AlignmentFlag.AlignRight)
        root.addStretch()

    def sync_from_settings(self, settings: Settings) -> None:
        """Update form fields when provider or model changes from the main bar."""
        self._settings = settings
        alias_map = {"cloud": "openai", "local": "ollama"}
        mode = alias_map.get(settings.provider.lower(), settings.provider.lower())
        idx = self.provider_combo.findText(mode)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        self.gemini_model_input.setText(settings.gemini_model)
        self.openai_model_input.setText(settings.openai_model)
        self.ollama_model_input.setText(settings.ollama_model)

    def _on_apply(self) -> None:
        new_settings = replace(
            self._settings,
            provider=self.provider_combo.currentText().strip().lower(),
            gemini_model=self.gemini_model_input.text().strip(),
            openai_model=self.openai_model_input.text().strip() or self._settings.openai_model,
            ollama_model=self.ollama_model_input.text().strip() or self._settings.ollama_model,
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
        self._settings = new_settings
        self._theme = new_theme
        self.settings_applied.emit(new_settings, new_theme)
