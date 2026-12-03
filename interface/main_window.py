"""Fallout-inspired Pip-Boy & RobCo main chassis window for ZETRO."""

from __future__ import annotations

from datetime import datetime
import logging
import time

from PySide6.QtCore import QThread, QTimer
from PySide6.QtGui import QCloseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config.settings import Settings
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.crt_effects import CRTOverlay
from interface.screens import (
    MemoryScreen,
    ModulesScreen,
    SettingsScreen,
    StatusScreen,
    TerminalScreen,
)
from interface.theme import ThemeConfig, build_stylesheet
from interface.worker import ChatWorker
from providers.base_provider import ProviderError, ProviderResponse


class ZetroMainWindow(QMainWindow):
    """RobCo / Pip-Boy terminal chassis window for ZETRO."""

    TAB_NAMES: tuple[str, ...] = (
        "STATUS",
        "TERMINAL",
        "MEMORY",
        "MODULES",
        "SETTINGS",
    )

    def __init__(
        self,
        settings: Settings,
        brain: ZetroBrain,
        theme: ThemeConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._brain = brain
        self._theme = theme if theme is not None else ThemeConfig()
        self._start_time = time.monotonic()
        self._logger = logging.getLogger("zetro.gui")
        self._thread: QThread | None = None
        self._worker: ChatWorker | None = None

        self.setWindowTitle("ZETRO — ROBOTIC INTELLIGENCE TERMINAL [ZTRO-01]")
        self.resize(1120, 740)
        self.setMinimumSize(840, 560)

        self._build_ui()
        self._apply_theme(self._theme)
        self._sync_status_displays()
        self.switch_tab(1)  # Start on [ TERMINAL ]

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start()
        self._update_clock()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # 1. Industrial Top Chassis Header
        header_frame = QFrame()
        header_frame.setObjectName("ChassisHeader")
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.brand_label = QLabel("ZETRO // ROBOTIC INTELLIGENCE TERMINAL")
        self.brand_label.setObjectName("HeaderTitle")
        title_col.addWidget(self.brand_label)

        self.subtitle_label = QLabel("UNIT DESIGNATION: ZTRO-01   |   ROBCO OS v3.11")
        self.subtitle_label.setObjectName("HeaderSubtitle")
        title_col.addWidget(self.subtitle_label)
        header_layout.addLayout(title_col)

        header_layout.addStretch()

        self.link_label = QLabel("LINK: ESTABLISHED")
        self.link_label.setObjectName("StatusOk")
        header_layout.addWidget(self.link_label)

        self.clock_label = QLabel("00:00:00")
        self.clock_label.setObjectName("PromptLabel")
        header_layout.addWidget(self.clock_label)

        root.addWidget(header_frame)

        # 2. Mechanical Navigation Tabs
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.nav_buttons: list[QPushButton] = []
        for idx, name in enumerate(self.TAB_NAMES):
            btn = QPushButton(f"[ {name} ]")
            btn.setObjectName("NavTab")
            btn.clicked.connect(lambda _checked=False, i=idx: self.switch_tab(i))
            nav_row.addWidget(btn)
            self.nav_buttons.append(btn)
        nav_row.addStretch()
        root.addLayout(nav_row)

        # 3. Stacked Screens
        self.stack = QStackedWidget()
        self.status_screen = StatusScreen(self._settings, self._brain, self._start_time)
        self.terminal_screen = TerminalScreen(self._theme)
        self.memory_screen = MemoryScreen(self._brain.memory_manager)
        self.modules_screen = ModulesScreen()
        self.settings_screen = SettingsScreen(self._settings, self._theme)

        self.terminal_screen.send_requested.connect(self._on_send_message)
        self.terminal_screen.clear_requested.connect(self._on_clear_terminal)
        self.memory_screen.status_message.connect(self._on_status_notice)
        self.settings_screen.settings_applied.connect(self._on_settings_applied)

        self.stack.addWidget(self.status_screen)    # 0
        self.stack.addWidget(self.terminal_screen)  # 1
        self.stack.addWidget(self.memory_screen)    # 2
        self.stack.addWidget(self.modules_screen)   # 3
        self.stack.addWidget(self.settings_screen)  # 4
        root.addWidget(self.stack, stretch=1)

        # 4. Bottom Pip-Boy Status Footer
        footer_frame = QFrame()
        footer_frame.setObjectName("ChassisFooter")
        footer_layout = QHBoxLayout(footer_frame)
        footer_layout.setContentsMargins(12, 6, 12, 6)

        self.footer_left = QLabel("PROVIDER: ---")
        footer_layout.addWidget(self.footer_left)
        footer_layout.addStretch()

        self.footer_center = QLabel("STATUS: READY")
        footer_layout.addWidget(self.footer_center)
        footer_layout.addStretch()

        self.footer_right = QLabel("ARCHIVE: 0 RECORDS")
        footer_layout.addWidget(self.footer_right)
        root.addWidget(footer_frame)

        # 5. CRT Overlay (non-interactive)
        self.crt_overlay = CRTOverlay(self._theme, parent=central)
        self.crt_overlay.setGeometry(central.rect())
        self.crt_overlay.raise_()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "crt_overlay") and self.centralWidget() is not None:
            self.crt_overlay.setGeometry(self.centralWidget().rect())
            self.crt_overlay.raise_()

    def switch_tab(self, index: int) -> None:
        """Switch active screen and update mechanical tab highlight."""
        if index < 0 or index >= self.stack.count():
            return
        self.stack.setCurrentIndex(index)
        for idx, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", idx == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if index == 0:
            self.status_screen.refresh(self._settings)
        elif index == 2:
            self.memory_screen.refresh()

        self._play_beep(880, 22)

    def _update_clock(self) -> None:
        self.clock_label.setText(datetime.now().strftime("%H:%M:%S"))

    def _play_beep(self, freq: int, duration_ms: int) -> None:
        if not self._theme.sound_effects_enabled:
            return
        try:
            import winsound

            winsound.Beep(freq, duration_ms)
        except Exception:
            pass

    def _apply_theme(self, theme: ThemeConfig) -> None:
        self._theme = theme
        app = QApplication.instance()
        qss = build_stylesheet(theme)
        if app is not None:
            app.setStyleSheet(qss)
        else:
            self.setStyleSheet(qss)
        self.terminal_screen.apply_theme(theme)
        self.crt_overlay.apply_config(theme)

    def _sync_status_displays(self) -> None:
        provider = self._brain.active_provider_name.upper()
        model = self._brain.active_model_name or "UNSET"
        self.terminal_screen.set_connection_meta(provider, model, healthy=True)
        self.footer_left.setText(f"PROVIDER: {provider} | MODEL: {model}")

        mem = self._brain.memory_manager
        mem_count = len(mem.list_memories(limit=500)) if mem is not None else 0
        self.footer_right.setText(f"ARCHIVE: {mem_count} RECORDS")

    def _on_status_notice(self, message: str, is_error: bool) -> None:
        self.footer_center.setText(f"STATUS: {message}")
        self.link_label.setText("LINK: FAULT" if is_error else "LINK: ESTABLISHED")
        self.link_label.setObjectName("StatusErr" if is_error else "StatusOk")
        self.link_label.style().unpolish(self.link_label)
        self.link_label.style().polish(self.link_label)
        self._sync_status_displays()

    def _on_settings_applied(self, new_settings: Settings, new_theme: ThemeConfig) -> None:
        self._apply_theme(new_theme)
        try:
            new_router = AIRouter(new_settings)
            self._settings = new_settings
            self._brain.update_router(new_router)
            self._sync_status_displays()
            self.status_screen.refresh(new_settings)
            self._on_status_notice(
                f"CONFIG UPDATED ({self._brain.active_provider_name.upper()})",
                is_error=False,
            )
            self.terminal_screen.append_system_message(
                f"CONFIGURATION APPLIED: PROVIDER={self._brain.active_provider_name.upper()} "
                f"MODEL={self._brain.active_model_name or 'UNSET'}",
                is_error=False,
            )
        except ProviderError as exc:
            self._on_status_notice(str(exc), is_error=True)

    def _on_clear_terminal(self) -> None:
        if self._thread is not None:
            return
        self._brain.clear_history()
        self.terminal_screen.clear_terminal()
        self._on_status_notice("TERMINAL BUFFER CLEARED", is_error=False)

    def _on_send_message(self, text: str) -> None:
        if self._thread is not None:
            return

        self._play_beep(660, 25)
        self.terminal_screen.append_user_message(text)
        self.terminal_screen.set_busy(True)
        self._on_status_notice(
            f"QUERYING {self._brain.active_provider_name.upper()}...",
            is_error=False,
        )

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
        self._play_beep(988, 30)
        self.terminal_screen.append_ai_message(
            response.provider,
            response.model,
            response.content,
        )
        self._on_status_notice(f"READY ({response.provider.upper()})", is_error=False)

    def _on_worker_error(self, error_msg: str) -> None:
        self._play_beep(330, 60)
        self.terminal_screen.append_system_message(error_msg, is_error=True)
        self._on_status_notice(error_msg, is_error=True)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self.terminal_screen.set_busy(False)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure background worker thread and timers stop cleanly on close."""
        self._clock_timer.stop()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
        super().closeEvent(event)
