"""Fallout-inspired Pip-Boy & RobCo main chassis window for ZETRO."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import logging
import os
import threading
import time

from PySide6.QtCore import Qt, QThread, QTimer, Slot
from PySide6.QtGui import QCloseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from browser.engine import get_shared_browser_engine
from config.config_manager import ConfigManager
from config.preferences import (
    save_permission_preferences,
    save_user_preferences,
    save_voice_preferences,
)
from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import (
    ConnectionStatus,
    DiscoverySnapshot,
    ProviderStatus,
)
from core.router import AIRouter
from interface.agent_control_screen import AgentControlScreen
from interface.approval_dialog import AuthorizationDialog, PathSelectionDialog, parse_approval_request
from interface.browser_screen import BrowserScreen
from interface.crt_effects import CRTOverlay
from interface.screens import (
    MemoryScreen,
    ModulesScreen,
    SettingsScreen,
    StatusScreen,
    TerminalScreen,
)
from interface.tasks_screen import TasksScreen
from interface.theme import ThemeConfig, build_stylesheet
from interface.worker import (
    ChatWorker,
    DiscoveryWorker,
    ProviderConnectionWorker,
    TTSWorker,
    TranscriptionWorker,
)
from providers.base_provider import ProviderError, ProviderResponse
from security.credential_manager import CredentialManager, SecureStorageError
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager, is_actionable_task
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry
from voice.audio import AudioError, AudioRecorder
from voice.config import VoiceSettings
from voice.stt import LocalSTT, TranscriptionResult
from voice.tts import LocalTTS


class ZetroMainWindow(QMainWindow):
    """RobCo / Pip-Boy terminal chassis window for ZETRO."""

    TAB_NAMES: tuple[str, ...] = (
        "STATUS",
        "TERMINAL",
        "TASKS",
        "MEMORY",
        "MODULES",
        "BROWSER",
        "AGENT CONTROL",
        "SETTINGS",
    )

    _OK_STATUSES: frozenset[str] = frozenset({ConnectionStatus.CONNECTED})
    _WARN_STATUSES: frozenset[str] = frozenset(
        {
            ConnectionStatus.CHECKING,
            ConnectionStatus.NOT_CONFIGURED,
            ConnectionStatus.MODEL_NOT_INSTALLED,
            ConnectionStatus.NO_LOCAL_MODELS,
        }
    )

    def __init__(
        self,
        settings: Settings,
        brain: ZetroBrain,
        theme: ThemeConfig | None = None,
        voice_settings: VoiceSettings | None = None,
        task_manager: TaskManager | None = None,
        task_executor: TaskExecutor | None = None,
        permission_manager: PermissionManager | None = None,
        config_manager: ConfigManager | None = None,
        stt: LocalSTT | None = None,
        tts: LocalTTS | None = None,
        recorder: AudioRecorder | None = None,
        auto_discover: bool = True,
        poll_interval_ms: int = 20000,
        credential_manager: CredentialManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._brain = brain
        self._theme = theme if theme is not None else ThemeConfig()
        self._voice = voice_settings if voice_settings is not None else VoiceSettings()
        self._task_manager = task_manager
        self._config_manager = config_manager
        self._permission_manager = (
            permission_manager
            if permission_manager is not None
            else PermissionManager(
                allowed_dirs=settings.allowed_dirs,
                require_confirmation=settings.require_confirmation,
                mode=PermissionMode.PARTIAL_PERMISSION,
                base_dir=settings.base_dir,
            )
        )
        if task_executor is not None:
            self._task_executor: TaskExecutor | None = task_executor
        elif task_manager is not None:
            t_cfg = config_manager.to_task_settings() if config_manager is not None else None
            self._task_executor = TaskExecutor(
                router=brain.router,
                task_manager=task_manager,
                tool_registry=create_default_registry(),
                permission_manager=self._permission_manager,
                memory_manager=brain.memory_manager,
                max_steps=t_cfg.max_steps if t_cfg is not None else 12,
                autonomous_planning_enabled=t_cfg.autonomous_planning_enabled if t_cfg is not None else True,
                max_recovery_attempts=t_cfg.max_recovery_attempts if t_cfg is not None else 3,
                max_execution_duration_s=t_cfg.max_execution_duration_s if t_cfg is not None else 300,
                require_bulk_approval=t_cfg.require_bulk_approval if t_cfg is not None else True,
                allow_safe_retries=t_cfg.allow_safe_retries if t_cfg is not None else True,
                prefer_local_planning=t_cfg.prefer_local_planning if t_cfg is not None else True,
            )
        else:
            self._task_executor = None
        self._active_task_id: str | None = None
        self._active_cancel_event: threading.Event | None = None
        self._active_pause_event: threading.Event | None = None
        self._stt = stt if stt is not None else LocalSTT(model_size=self._voice.stt_model)
        self._tts = tts if tts is not None else LocalTTS()
        self._recorder = (
            recorder
            if recorder is not None
            else AudioRecorder(speech_threshold=self._voice.input_sensitivity)
        )
        self._muted = False
        self._last_spoken_response_id: int | None = None
        self._last_submitted_transcript: str = ""
        self._last_submitted_time: float = 0.0

        self._start_time = time.monotonic()
        self._logger = logging.getLogger("zetro.gui")
        self._snapshot: DiscoverySnapshot | None = None
        self._last_logged_statuses: dict[str, str] = {}
        self._credentials = credential_manager if credential_manager is not None else CredentialManager()
        self._closing = False
        self._pending_discovery_mode: str | None = None

        self._thread: QThread | None = None
        self._worker: ChatWorker | None = None
        self._discovery_thread: QThread | None = None
        self._discovery_worker: DiscoveryWorker | None = None
        self._stt_thread: QThread | None = None
        self._stt_worker: TranscriptionWorker | None = None
        self._tts_thread: QThread | None = None
        self._tts_worker: TTSWorker | None = None

        self.setWindowTitle("ZETRO — ROBOTIC INTELLIGENCE TERMINAL [ZTRO-01]")
        self.resize(1120, 740)
        self.setMinimumSize(840, 560)

        self._build_ui()
        self._apply_theme(self._theme)
        self._populate_provider_and_model_controls()
        self._sync_status_displays()
        self.terminal_screen.set_stt_telemetry(
            f"STT: {self._stt.model_size} | {self._stt.backend_label}"
        )
        self.switch_tab(1)  # Start on [ TERMINAL ]

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(1000)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start()
        self._update_clock()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(max(5000, poll_interval_ms))
        self._poll_timer.timeout.connect(lambda: self.start_discovery(mode="ollama"))

        self._continuous_timer = QTimer(self)
        self._continuous_timer.setInterval(150)
        self._continuous_timer.timeout.connect(self._on_continuous_cycle)

        self._level_timer = QTimer(self)
        self._level_timer.setInterval(90)
        self._level_timer.timeout.connect(self._on_poll_audio_level)

        if auto_discover:
            self._poll_timer.start()
            QTimer.singleShot(50, lambda: self.start_discovery(mode="all"))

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

        self.link_label = QLabel(f"STATUS: {ConnectionStatus.CHECKING}")
        self.link_label.setObjectName("StatusWarn")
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

        # 3. AI Control Center Bar (Dynamic Provider + Model Selector)
        control_frame = QFrame()
        control_frame.setObjectName("PipPanel")
        control_layout = QHBoxLayout(control_frame)
        control_layout.setContentsMargins(12, 6, 12, 6)
        control_layout.setSpacing(10)

        control_layout.addWidget(QLabel("AI PROVIDER:"))
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["auto", "gemini", "openai", "groq", "ollama"])
        self.provider_combo.setMinimumWidth(120)
        self.provider_combo.currentTextChanged.connect(self._on_provider_combo_changed)
        control_layout.addWidget(self.provider_combo)

        control_layout.addWidget(QLabel("AI MODEL:"))
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(220)
        self.model_combo.currentTextChanged.connect(self._on_model_combo_changed)
        control_layout.addWidget(self.model_combo, stretch=1)

        self.provider_status_label = QLabel(ConnectionStatus.CHECKING)
        self.provider_status_label.setObjectName("StatusWarn")
        control_layout.addWidget(self.provider_status_label)

        root.addWidget(control_frame)

        # 4. Stacked Screens
        self.stack = QStackedWidget()
        self.status_screen = StatusScreen(self._settings, self._brain, self._start_time)
        self.terminal_screen = TerminalScreen(self._theme)
        self.tasks_screen = TasksScreen(
            self._task_manager,
            permission_manager=self._permission_manager,
        )
        self.memory_screen = MemoryScreen(self._brain.memory_manager)
        self.modules_screen = ModulesScreen(
            router=self._brain.router,
            tool_registry=create_default_registry(),
            permission_manager=self._permission_manager,
        )
        self.browser_screen = BrowserScreen(browser_engine=get_shared_browser_engine())
        self.agent_control_screen = AgentControlScreen(
            browser_engine=get_shared_browser_engine(),
            config_manager=self._config_manager,
            router=self._brain.router,
        )
        self.settings_screen = SettingsScreen(
            self._settings,
            self._theme,
            self._voice,
            permission_manager=self._permission_manager,
            credential_manager=self._credentials,
            config_manager=self._config_manager,
        )

        self.terminal_screen.send_requested.connect(
            lambda txt: self._on_send_message(txt, source="text")
        )
        self.terminal_screen.clear_requested.connect(self._on_clear_terminal)
        self.terminal_screen.ptt_clicked.connect(self._on_ptt_clicked)
        self.terminal_screen.continuous_toggled.connect(self._on_continuous_toggled)
        self.terminal_screen.stop_speaking_clicked.connect(self._on_stop_speaking)
        self.terminal_screen.mute_toggled.connect(self._on_mute_toggled)
        self.tasks_screen.create_task_requested.connect(self._on_manual_task_create)
        self.tasks_screen.pause_requested.connect(self._on_task_pause)
        self.tasks_screen.resume_requested.connect(self._on_task_resume)
        self.tasks_screen.cancel_requested.connect(self._on_task_cancel)
        self.tasks_screen.retry_requested.connect(self._on_task_retry)
        self.tasks_screen.delete_requested.connect(self._on_task_delete)
        self.tasks_screen.clear_history_requested.connect(self._on_task_clear_history)
        self.tasks_screen.approval_decided.connect(self._on_task_approval_decided)
        self.tasks_screen.status_notice.connect(
            lambda msg: self.footer_center.setText(f"STATUS: {msg}")
        )
        self.memory_screen.status_message.connect(self._on_status_notice)
        self.browser_screen.status_message.connect(self._on_status_notice)
        self.agent_control_screen.status_message.connect(self._on_status_notice)
        self.agent_control_screen.start_task_requested.connect(self._on_manual_task_create)
        self.agent_control_screen.pause_task_requested.connect(self._on_task_pause)
        self.agent_control_screen.resume_task_requested.connect(self._on_task_resume)
        self.agent_control_screen.stop_immediately_requested.connect(self._on_stop_agent_immediately)
        self.settings_screen.settings_applied.connect(self._on_settings_applied)
        self.settings_screen.permissions_changed.connect(self._on_permissions_changed)
        self.settings_screen.credential_updated.connect(self._on_credential_updated)
        self.settings_screen.connection_test_requested.connect(self._on_connection_test_requested)
        self.settings_screen.config_reloaded.connect(self._on_config_reloaded)
        self._conn_threads: list[tuple[QThread, ProviderConnectionWorker]] = []

        self.stack.addWidget(self.status_screen)    # 0
        self.stack.addWidget(self.terminal_screen)  # 1
        self.stack.addWidget(self.tasks_screen)     # 2
        self.stack.addWidget(self.memory_screen)    # 3
        self.stack.addWidget(self.modules_screen)   # 4
        self.stack.addWidget(self.browser_screen)        # 5
        self.stack.addWidget(self.agent_control_screen)  # 6
        self.stack.addWidget(self.settings_screen)       # 7
        root.addWidget(self.stack, stretch=1)

        # 5. Bottom Pip-Boy Status Footer
        footer_frame = QFrame()
        footer_frame.setObjectName("ChassisFooter")
        footer_layout = QHBoxLayout(footer_frame)
        footer_layout.setContentsMargins(12, 6, 12, 6)

        self.footer_left = QLabel("PROVIDER: ---")
        footer_layout.addWidget(self.footer_left)
        footer_layout.addStretch()

        self.footer_center = QLabel("STATUS: INITIALIZING")
        footer_layout.addWidget(self.footer_center)
        footer_layout.addStretch()

        self.footer_right = QLabel("ARCHIVE: 0 RECORDS")
        footer_layout.addWidget(self.footer_right)
        root.addWidget(footer_frame)

        # 6. CRT Overlay (non-interactive)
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
            self.status_screen.refresh(self._settings, self._snapshot)
        elif index == 2:
            self.tasks_screen.refresh()
        elif index == 3:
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

    def start_discovery(self, mode: str = "all") -> None:
        """Launch background provider verification / Ollama discovery if idle."""
        if self._closing:
            return
        if self._discovery_thread is not None:
            if self._pending_discovery_mode is None or self._pending_discovery_mode == mode:
                self._pending_discovery_mode = mode
            else:
                self._pending_discovery_mode = "all"
            return

        if mode == "all":
            self._set_provider_status_badge(ConnectionStatus.CHECKING, "Verifying providers...")

        thread = QThread(self)
        worker = DiscoveryWorker(
            settings=self._settings,
            mode=mode,
            previous_snapshot=self._snapshot,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self.apply_discovery_snapshot)
        worker.finished.connect(thread.quit)
        thread.finished.connect(self._cleanup_discovery_worker)

        self._discovery_thread = thread
        self._discovery_worker = worker
        thread.start()

    def apply_discovery_snapshot(self, snapshot: DiscoverySnapshot) -> None:
        """Apply discovered Ollama models and verified provider statuses to UI."""
        self._snapshot = snapshot
        self._log_status_changes(snapshot)

        # If Ollama has local models and configured ollama_model is missing,
        # automatically select the first installed model.
        installed = [m.name for m in snapshot.ollama_models]
        if installed and self._settings.ollama_model not in installed:
            chosen = installed[0]
            self._settings = replace(self._settings, ollama_model=chosen)
            self._brain.update_router(AIRouter(self._settings))
            if self._task_executor is not None:
                self._task_executor.update_router(self._brain.router)
            save_user_preferences(self._settings)
            self.settings_screen.sync_from_settings(self._settings)
            updated_ollama = ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.CONNECTED,
                model=chosen,
                detail=f"{len(installed)} local model(s) installed.",
                available_models=tuple(installed),
            )
            self._snapshot = DiscoverySnapshot(
                gemini=snapshot.gemini,
                openai=snapshot.openai,
                groq=snapshot.groq,
                ollama=updated_ollama,
                ollama_models=snapshot.ollama_models,
            )

        self._brain.update_availability(self._snapshot)
        self._populate_provider_and_model_controls()
        self._sync_status_displays()
        self.status_screen.refresh(self._settings, self._snapshot)
        self.settings_screen.set_provider_card_status("gemini", self._snapshot.gemini)
        self.settings_screen.set_provider_card_status("openai", self._snapshot.openai)
        self.settings_screen.set_provider_card_status("groq", self._snapshot.groq)

    def _log_status_changes(self, snapshot: DiscoverySnapshot) -> None:
        """Log provider status transitions only when they change (no spam)."""
        for p_status in (snapshot.gemini, snapshot.openai, snapshot.groq, snapshot.ollama):
            prev = self._last_logged_statuses.get(p_status.provider)
            if prev != p_status.status:
                self._last_logged_statuses[p_status.provider] = p_status.status
                self._logger.info(
                    "Provider %s status -> %s (%s)",
                    p_status.provider,
                    p_status.status,
                    p_status.detail,
                )

    def _cleanup_discovery_worker(self) -> None:
        if self._discovery_worker is not None:
            self._discovery_worker.deleteLater()
            self._discovery_worker = None
        if self._discovery_thread is not None:
            self._discovery_thread.deleteLater()
            self._discovery_thread = None
        pending = self._pending_discovery_mode
        self._pending_discovery_mode = None
        if pending is not None and not self._closing:
            self.start_discovery(mode=pending)

    def _update_snapshot_provider(self, provider_id: str, status: ProviderStatus) -> None:
        pid = provider_id.lower()
        if pid not in ("gemini", "openai", "groq", "ollama"):
            return
        if self._snapshot is None:
            base = DiscoverySnapshot(
                gemini=ProviderStatus("gemini", ConnectionStatus.NOT_CONFIGURED, self._settings.gemini_model, ""),
                openai=ProviderStatus("openai", ConnectionStatus.NOT_CONFIGURED, self._settings.openai_model, ""),
                groq=ProviderStatus("groq", ConnectionStatus.NOT_CONFIGURED, self._settings.groq_model, ""),
                ollama=ProviderStatus("ollama", ConnectionStatus.CHECKING, self._settings.ollama_model, ""),
            )
        else:
            base = self._snapshot
        self._snapshot = DiscoverySnapshot(
            gemini=status if pid == "gemini" else base.gemini,
            openai=status if pid == "openai" else base.openai,
            groq=status if pid == "groq" else base.groq,
            ollama=status if pid == "ollama" else base.ollama,
            ollama_models=base.ollama_models,
        )
        self._brain.update_availability(self._snapshot)

    def _active_provider_status(self) -> ProviderStatus | None:
        if self._snapshot is None:
            return None
        mode = self._brain.active_provider_name
        if mode == "auto":
            gem_ok = self._snapshot.gemini.status == ConnectionStatus.CONNECTED
            oll_ok = self._snapshot.ollama.status == ConnectionStatus.CONNECTED
            if gem_ok and oll_ok:
                return ProviderStatus(
                    "auto",
                    ConnectionStatus.CONNECTED,
                    "AUTO",
                    "AUTO READY (Ollama + Gemini online)",
                )
            if oll_ok:
                return ProviderStatus(
                    "auto",
                    ConnectionStatus.CONNECTED,
                    "AUTO",
                    "AUTO READY (Local Ollama active)",
                )
            if gem_ok:
                return ProviderStatus(
                    "auto",
                    ConnectionStatus.CONNECTED,
                    "AUTO",
                    "AUTO READY (Cloud Gemini active)",
                )
            return ProviderStatus(
                "auto",
                ConnectionStatus.DISCONNECTED,
                "AUTO",
                "AUTO: No ready providers detected",
            )
        return {
            "gemini": self._snapshot.gemini,
            "openai": self._snapshot.openai,
            "groq": self._snapshot.groq,
            "ollama": self._snapshot.ollama,
        }.get(mode)

    def _populate_provider_and_model_controls(self) -> None:
        """Populate provider and model dropdowns without triggering feedback loops."""
        mode = self._brain.active_provider_name
        self.provider_combo.blockSignals(True)
        p_idx = self.provider_combo.findText(mode)
        if p_idx >= 0:
            self.provider_combo.setCurrentIndex(p_idx)
        self.provider_combo.blockSignals(False)

        self.model_combo.blockSignals(True)
        self.model_combo.clear()

        if mode == "auto":
            self.model_combo.addItem("AUTO (Ollama / Gemini)")
            self.model_combo.setEnabled(False)
        elif mode == "ollama":
            if self._snapshot is not None:
                models = [m.name for m in self._snapshot.ollama_models]
            else:
                models = []
            if models:
                self.model_combo.addItems(models)
                m_idx = self.model_combo.findText(self._settings.ollama_model)
                if m_idx >= 0:
                    self.model_combo.setCurrentIndex(m_idx)
                self.model_combo.setEnabled(True)
            else:
                self.model_combo.setEnabled(False)
        elif mode == "gemini":
            if self._settings.gemini_model:
                self.model_combo.addItem(self._settings.gemini_model)
            self.model_combo.setEnabled(self.model_combo.count() > 0)
        elif mode == "openai":
            if self._settings.openai_model:
                self.model_combo.addItem(self._settings.openai_model)
            self.model_combo.setEnabled(self.model_combo.count() > 0)
        elif mode == "groq":
            if self._snapshot is not None and self._snapshot.groq.available_models:
                self.model_combo.addItems(list(self._snapshot.groq.available_models))
                m_idx = self.model_combo.findText(self._settings.groq_model)
                if m_idx >= 0:
                    self.model_combo.setCurrentIndex(m_idx)
            elif self._settings.groq_model:
                self.model_combo.addItem(self._settings.groq_model)
            self.model_combo.setEnabled(self.model_combo.count() > 0)

        self.model_combo.blockSignals(False)

    def _set_provider_status_badge(self, status_text: str, detail: str = "") -> None:
        if status_text in self._OK_STATUSES:
            obj = "StatusOk"
        elif status_text in self._WARN_STATUSES:
            obj = "StatusWarn"
        else:
            obj = "StatusErr"

        self.provider_status_label.setText(status_text)
        self.provider_status_label.setToolTip(detail or status_text)
        self.provider_status_label.setObjectName(obj)
        self.provider_status_label.style().unpolish(self.provider_status_label)
        self.provider_status_label.style().polish(self.provider_status_label)

        self.link_label.setText(f"LINK: {status_text}")
        self.link_label.setObjectName(obj)
        self.link_label.style().unpolish(self.link_label)
        self.link_label.style().polish(self.link_label)

        if detail:
            self.footer_center.setText(f"STATUS: {detail}")

    def _sync_status_displays(self) -> None:
        provider = self._brain.active_provider_name.upper()
        model = self._brain.active_model_name or "UNSET"
        p_status = self._active_provider_status()

        if p_status is None:
            self._set_provider_status_badge(ConnectionStatus.CHECKING, "Checking provider...")
            healthy = True
        else:
            self._set_provider_status_badge(p_status.status, p_status.detail)
            healthy = p_status.status == ConnectionStatus.CONNECTED

        self.terminal_screen.set_connection_meta(provider, model, healthy=healthy)
        self.footer_left.setText(f"PROVIDER: {provider} | MODEL: {model}")

        mem = self._brain.memory_manager
        mem_count = len(mem.list_memories(limit=500)) if mem is not None else 0
        self.footer_right.setText(f"ARCHIVE: {mem_count} RECORDS")

    def _on_provider_combo_changed(self, mode: str) -> None:
        if self._thread is not None:
            return
        try:
            self._brain.switch_provider(mode)
            if self._config_manager is not None:
                self._config_manager.set_provider(mode)
                self._settings = self._config_manager.to_settings()
            else:
                self._settings = replace(self._settings, provider=mode)
                save_user_preferences(self._settings)
            self.settings_screen.sync_from_settings(self._settings)
            self._populate_provider_and_model_controls()
            self._sync_status_displays()
            self.modules_screen.refresh_capabilities(
                router=self._brain.router,
                permission_manager=self._permission_manager,
            )
            if mode == "ollama":
                self.start_discovery(mode="ollama")
        except ProviderError as exc:
            self._set_provider_status_badge(ConnectionStatus.ERROR, str(exc))

    def _on_model_combo_changed(self, model_name: str) -> None:
        if self._thread is not None or not model_name.strip():
            return
        mode = self._brain.active_provider_name
        if mode == "auto":
            return
        cleaned = model_name.strip()
        if self._config_manager is not None:
            self._config_manager.set_model(mode, cleaned)
            self._settings = self._config_manager.to_settings()
        else:
            if mode == "ollama":
                self._settings = replace(self._settings, ollama_model=cleaned)
            elif mode == "gemini":
                self._settings = replace(self._settings, gemini_model=cleaned)
            elif mode == "openai":
                self._settings = replace(self._settings, openai_model=cleaned)
            elif mode == "groq":
                self._settings = replace(self._settings, groq_model=cleaned)
            save_user_preferences(self._settings)

        self._brain.update_router(AIRouter(self._settings))
        if self._task_executor is not None:
            self._task_executor.update_router(self._brain.router)
        self.settings_screen.sync_from_settings(self._settings)
        self._sync_status_displays()
        self.modules_screen.refresh_capabilities(
            router=self._brain.router,
            permission_manager=self._permission_manager,
        )
        self.start_discovery(mode=mode)

    def _on_status_notice(self, message: str, is_error: bool) -> None:
        self.footer_center.setText(f"STATUS: {message}")
        if is_error:
            self._set_provider_status_badge(ConnectionStatus.ERROR, message)
        self._sync_status_displays()

    def _on_settings_applied(
        self,
        new_settings: Settings,
        new_theme: ThemeConfig,
        new_voice: VoiceSettings,
    ) -> None:
        self._apply_theme(new_theme)
        old_stt_model = self._voice.stt_model
        self._voice = new_voice
        save_voice_preferences(new_voice)
        self._recorder.set_speech_threshold(new_voice.input_sensitivity)
        if new_voice.stt_model != old_stt_model:
            self._stt = LocalSTT(model_size=new_voice.stt_model)
            self.terminal_screen.set_stt_telemetry(
                f"STT: {self._stt.model_size} | {self._stt.backend_label}"
            )
        if not new_voice.tts_enabled:
            self._on_stop_speaking()
        if not new_voice.voice_enabled and self._voice.continuous_listening_enabled:
            self._stop_continuous_listening()

        try:
            new_router = AIRouter(new_settings)
            self._settings = new_settings
            self._brain.update_router(new_router)
            if self._task_executor is not None:
                self._task_executor.update_router(new_router)
            if self._config_manager is not None:
                self._config_manager.save_from_settings(
                    self._settings,
                    theme=new_theme,
                    voice=new_voice,
                    permission_mode=self._permission_manager.mode,
                    allowed_dirs=self._permission_manager.allowed_dirs,
                )
            else:
                save_user_preferences(self._settings)
            self.settings_screen.sync_from_settings(self._settings)
            self._populate_provider_and_model_controls()
            self._sync_status_displays()
            self.modules_screen.refresh_capabilities(
                router=self._brain.router,
                permission_manager=self._permission_manager,
            )
            self.status_screen.refresh(new_settings, self._snapshot)
            self.terminal_screen.append_system_message(
                f"CONFIGURATION APPLIED: PROVIDER={self._brain.active_provider_name.upper()} "
                f"MODEL={self._brain.active_model_name or 'UNSET'}",
                is_error=False,
            )
            self.start_discovery(mode="all")
        except ProviderError as exc:
            self._set_provider_status_badge(ConnectionStatus.ERROR, str(exc))

    def _on_clear_terminal(self) -> None:
        if self._thread is not None:
            return
        self._brain.clear_history()
        self.terminal_screen.clear_terminal()
        self.footer_center.setText("STATUS: TERMINAL BUFFER CLEARED")

    def _on_send_message(self, text: str, source: str = "text") -> None:
        if self._thread is not None:
            return

        if self._handle_terminal_command(text):
            return

        task_id: str | None = None
        if self._task_manager is not None and is_actionable_task(text):
            record, created = self._task_manager.create_task(
                request=text,
                source=source,
                provider=self._brain.active_provider_name,
                model=self._brain.active_model_name,
            )
            task_id = record.id
            self.tasks_screen.refresh(select_task_id=task_id)
            if not created:
                self.terminal_screen.append_system_message(
                    f"Duplicate active task {record.id} already queued/running.",
                    is_error=False,
                )
                return

        self._execute_query(text, task_id=task_id)

    def _execute_query(
        self,
        text: str,
        task_id: str | None = None,
        resume_from_checkpoint: bool = False,
    ) -> None:
        if self._thread is not None:
            return

        self._play_beep(660, 25)
        self.terminal_screen.append_user_message(text)
        self.terminal_screen.set_busy(True)
        self.provider_combo.setEnabled(False)
        self.model_combo.setEnabled(False)
        self.footer_center.setText(
            f"STATUS: QUERYING {self._brain.active_provider_name.upper()}..."
        )

        cancel_event = threading.Event()
        pause_event = threading.Event()
        self._active_task_id = task_id
        self._active_cancel_event = cancel_event
        self._active_pause_event = pause_event

        thread = QThread(self)
        worker = ChatWorker(
            self._brain,
            text,
            task_manager=self._task_manager,
            task_id=task_id,
            cancel_event=cancel_event,
            pause_event=pause_event,
            resume_from_checkpoint=resume_from_checkpoint,
            task_executor=self._task_executor,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.task_updated.connect(
            self._on_worker_task_updated,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.approval_requested.connect(
            self._on_worker_approval_requested,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.disambiguation_requested.connect(
            self._on_worker_disambiguation_requested,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.finished.connect(self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
        worker.error.connect(self._on_worker_error, Qt.ConnectionType.QueuedConnection)
        worker.cancelled.connect(self._on_worker_cancelled, Qt.ConnectionType.QueuedConnection)
        worker.paused.connect(self._on_worker_paused, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        worker.cancelled.connect(thread.quit)
        worker.paused.connect(thread.quit)
        thread.finished.connect(self._cleanup_worker)

        self._thread = thread
        self._worker = worker
        thread.start()

    @Slot(str)
    def _on_worker_task_updated(self, task_id: str) -> None:
        """Safely refresh TasksScreen on the main GUI thread."""
        self.tasks_screen.refresh(select_task_id=task_id)
        self.settings_screen.refresh_permissions_ui()

    @Slot(str)
    def _on_worker_cancelled(self, task_id: str) -> None:
        self.terminal_screen.append_system_message(
            f"Task {task_id} cancelled.", is_error=False
        )
        self.footer_center.setText(f"STATUS: TASK {task_id} CANCELLED")
        self.tasks_screen.refresh(select_task_id=task_id)

    @Slot(str)
    def _on_worker_paused(self, task_id: str) -> None:
        self.terminal_screen.append_system_message(
            f"Task {task_id} paused at safe checkpoint.", is_error=False
        )
        self.footer_center.setText(f"STATUS: TASK {task_id} PAUSED")
        self.tasks_screen.refresh(select_task_id=task_id)

    def _on_manual_task_create(self, text: str) -> None:
        if self._task_manager is None:
            return
        record, created = self._task_manager.create_task(
            request=text,
            source="manual",
            provider=self._brain.active_provider_name,
            model=self._brain.active_model_name,
        )
        self.tasks_screen.refresh(select_task_id=record.id)
        if created and self._thread is None:
            self._execute_query(record.original_request, task_id=record.id)

    def _on_task_pause(self, task_id: str) -> None:
        if self._task_manager is None:
            return
        if self._active_task_id == task_id and self._active_pause_event is not None:
            self._active_pause_event.set()
            self.footer_center.setText(f"STATUS: PAUSING TASK {task_id} AT NEXT STEP...")
            return
        task = self._task_manager.get_task(task_id)
        if task and task.status in TaskStatus.ACTIVE_SET:
            self._task_manager.pause_task(task_id)
            self.tasks_screen.refresh(select_task_id=task_id)

    def _on_task_resume(self, task_id: str) -> None:
        if self._task_manager is None:
            return
        task = self._task_manager.get_task(task_id)
        if task and task.status in (TaskStatus.PAUSED, TaskStatus.INTERRUPTED):
            if (
                task.status == TaskStatus.INTERRUPTED
                and self._config_manager is not None
                and not self._config_manager.to_task_settings().resume_interrupted_tasks
            ):
                self.footer_center.setText("STATUS: RESUME INTERRUPTED TASKS IS DISABLED IN SETTINGS")
                return
            self._task_manager.resume_task(task_id)
            self.tasks_screen.refresh(select_task_id=task_id)
            if self._thread is None:
                self._execute_query(
                    task.original_request,
                    task_id=task.id,
                    resume_from_checkpoint=True,
                )

    def _on_task_cancel(self, task_id: str) -> None:
        if self._task_manager is None:
            return
        if self._active_task_id == task_id and self._active_cancel_event is not None:
            self._active_cancel_event.set()
            return
        task = self._task_manager.get_task(task_id)
        if task and task.status in TaskStatus.ACTIVE_SET:
            self._task_manager.cancel_task(task_id)
            self.tasks_screen.refresh(select_task_id=task_id)

    def _on_task_retry(self, task_id: str) -> None:
        if self._task_manager is None or self._thread is not None:
            return
        old = self._task_manager.get_task(task_id)
        if old is None:
            return
        new_rec, _ = self._task_manager.create_task(
            request=old.original_request,
            source=old.source,
            provider=self._brain.active_provider_name,
            model=self._brain.active_model_name,
            prevent_duplicate=False,
        )
        self.tasks_screen.refresh(select_task_id=new_rec.id)
        self._execute_query(new_rec.original_request, task_id=new_rec.id)

    def _on_task_delete(self, task_id: str) -> None:
        if self._task_manager is None:
            return
        if self._active_task_id == task_id and self._thread is not None:
            if self._active_cancel_event is not None:
                self._active_cancel_event.set()
            self.footer_center.setText(
                f"STATUS: CANCELLED RUNNING TASK {task_id}; CLICK DELETE AGAIN ONCE STOPPED"
            )
            return
        if self._task_manager.delete_task(task_id):
            self.tasks_screen.refresh()
            self.footer_center.setText(f"STATUS: DELETED TASK {task_id}")

    def _on_task_clear_history(self) -> None:
        if self._task_manager is None:
            return
        if self._thread is not None:
            self.footer_center.setText("STATUS: WAIT FOR RUNNING TASK TO FINISH BEFORE CLEARING")
            return
        removed = self._task_manager.clear_all_tasks()
        self.tasks_screen.refresh()
        self.footer_center.setText(f"STATUS: CLEARED {removed} TASK RECORD(S)")

    def _on_permissions_changed(self) -> None:
        save_permission_preferences(
            self._permission_manager.mode,
            self._permission_manager.allowed_dirs,
        )
        self.modules_screen.refresh_capabilities(
            router=self._brain.router,
            permission_manager=self._permission_manager,
        )
        self.footer_center.setText(
            f"STATUS: PERMISSION MODE = {self._permission_manager.mode}"
        )

    def _on_credential_updated(self, provider_id: str) -> None:
        """Reload credentials from OS store without logging or exposing any key."""
        cm = self._credentials
        pid = provider_id.strip().lower()
        try:
            gemini_fb = (
                (os.getenv("GEMINI_API_KEY") or None)
                if pid == "gemini"
                else (self._settings.gemini_api_key or os.getenv("GEMINI_API_KEY") or None)
            )
            openai_fb = (
                (os.getenv("OPENAI_API_KEY") or None)
                if pid == "openai"
                else (self._settings.openai_api_key or os.getenv("OPENAI_API_KEY") or None)
            )
            groq_fb = (
                (os.getenv("GROQ_API_KEY") or None)
                if pid == "groq"
                else (self._settings.groq_api_key or os.getenv("GROQ_API_KEY") or None)
            )
            gemini_key = cm.get_credential("gemini", env_fallback=gemini_fb)
            openai_key = cm.get_credential("openai", env_fallback=openai_fb)
            groq_key = cm.get_credential("groq", env_fallback=groq_fb)
            self._settings = replace(
                self._settings,
                gemini_api_key=gemini_key,
                openai_api_key=openai_key,
                groq_api_key=groq_key,
            )
            new_router = AIRouter(self._settings)
            self._brain.update_router(new_router)
            if self._task_executor is not None:
                self._task_executor.update_router(new_router)
            self.settings_screen.sync_credentials_only(
                self._settings,
                preserve_unsaved_keys=True,
            )
            if pid in ("gemini", "openai", "groq"):
                has_key = {
                    "gemini": bool(gemini_key),
                    "openai": bool(openai_key),
                    "groq": bool(groq_key),
                }[pid]
                model_name = {
                    "gemini": self._settings.gemini_model,
                    "openai": self._settings.openai_model,
                    "groq": self._settings.groq_model,
                }[pid]
                self._update_snapshot_provider(
                    pid,
                    ProviderStatus(
                        provider=pid,
                        status=ConnectionStatus.KEY_SAVED if has_key else ConnectionStatus.NOT_CONFIGURED,
                        model=model_name,
                        detail="API key saved; verifying connection..." if has_key else f"{pid.upper()} API key is not configured.",
                    ),
                )
            elif self._snapshot is not None:
                self._brain.update_availability(self._snapshot)

            self._populate_provider_and_model_controls()
            self._sync_status_displays()
            self.status_screen.refresh(self._settings, self._snapshot)
            self.modules_screen.refresh_capabilities(
                router=self._brain.router,
                permission_manager=self._permission_manager,
            )
            self.footer_center.setText(
                f"STATUS: UPDATED SECURE CREDENTIAL FOR {provider_id.upper()}"
            )
            if pid in ("gemini", "openai", "groq"):
                self.start_discovery(mode=pid)
        except SecureStorageError as exc:
            self.footer_center.setText(f"STATUS: SECURE STORAGE ERROR ({exc})")

    def _on_connection_test_requested(self, provider_id: str, model_name: str) -> None:
        """Run an async minimal API connection test on a background QThread."""
        cm = self._credentials
        pid = provider_id.strip().lower()
        env_fallbacks = {
            "gemini": os.getenv("GEMINI_API_KEY") or None,
            "openai": os.getenv("OPENAI_API_KEY") or None,
            "groq": os.getenv("GROQ_API_KEY") or None,
        }
        default_models = {
            "gemini": self._settings.gemini_model,
            "openai": self._settings.openai_model,
            "groq": self._settings.groq_model,
        }
        api_key = self.settings_screen.pending_api_key(pid) or None
        if api_key is None:
            try:
                api_key = cm.get_credential(pid, env_fallback=env_fallbacks.get(pid))
            except SecureStorageError as exc:
                self.settings_screen.set_provider_card_status(
                    pid,
                    ProviderStatus(
                        provider=pid,
                        status=ConnectionStatus.SECURE_STORAGE_ERROR,
                        model=model_name,
                        detail=str(exc),
                    ),
                )
                return

        chosen_model = model_name.strip() or default_models.get(pid, "")
        thread = QThread(self)
        worker = ProviderConnectionWorker(pid, api_key, chosen_model)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.result_ready.connect(
            self._on_connection_test_result,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.result_ready.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        pair = (thread, worker)
        self._conn_threads.append(pair)
        thread.finished.connect(lambda: self._conn_threads.remove(pair) if pair in self._conn_threads else None)
        thread.start()

    @Slot(str, object)
    def _on_connection_test_result(self, provider_id: str, status: ProviderStatus) -> None:
        self.settings_screen.set_provider_card_status(provider_id, status)
        if self._config_manager is not None:
            self._config_manager.set_provider_status(provider_id, status.status)
        self._update_snapshot_provider(provider_id, status)
        self._populate_provider_and_model_controls()
        self._sync_status_displays()
        self.status_screen.refresh(self._settings, self._snapshot)
        self.footer_center.setText(
            f"STATUS: {provider_id.upper()} CONNECTION = {status.status}"
        )

    def _on_config_reloaded(self) -> None:
        """Apply reloaded ConfigManager state across all runtime components."""
        if self._config_manager is None:
            return
        self._settings = self._config_manager.to_settings()
        self._apply_theme(self._config_manager.to_theme_config())
        self._voice = self._config_manager.to_voice_settings()
        new_router = AIRouter(self._settings)
        self._brain.update_router(new_router)
        if self._task_executor is not None:
            self._task_executor.update_router(new_router)
        self.settings_screen.sync_from_settings(self._settings)
        self._populate_provider_and_model_controls()
        self._sync_status_displays()
        self.modules_screen.refresh_capabilities(
            router=self._brain.router,
            permission_manager=self._permission_manager,
        )
        self.terminal_screen.append_system_message(
            f"CONFIG RELOADED: PROVIDER={self._brain.active_provider_name.upper()} MODEL={self._brain.active_model_name or 'UNSET'}",
            is_error=False,
        )

    def _handle_terminal_command(self, raw_text: str) -> bool:
        """Handle `/settings`, `/provider`, and `/model` terminal commands synchronously."""
        cmd = raw_text.strip()
        if not cmd.startswith("/"):
            return False

        parts = cmd.split()
        head = parts[0].lower()

        if head == "/settings":
            sub = parts[1].lower() if len(parts) > 1 else "show"
            if sub == "show":
                cfg_path = str(self._config_manager.config_path) if self._config_manager else "in-memory"
                last_saved = self._config_manager.last_saved_at if self._config_manager else "-"
                self.terminal_screen.append_system_message(
                    f"SETTINGS // PROVIDER={self._brain.active_provider_name.upper()} | "
                    f"MODEL={self._brain.active_model_name or 'UNSET'} | "
                    f"PERM={self._permission_manager.mode} | FREE_MODE={self._settings.free_mode_only} | "
                    f"FILE={cfg_path} | SAVED={last_saved}",
                    is_error=False,
                )
                return True
            if sub == "reload":
                if self._config_manager is not None:
                    self._config_manager.reload()
                    self._on_config_reloaded()
                else:
                    self.terminal_screen.append_system_message("No ConfigManager attached.", is_error=True)
                return True
            if sub == "validate":
                errs = self._config_manager.validate() if self._config_manager else self._settings.validate()
                msg = "SETTINGS VALIDATION: OK" if not errs else "SETTINGS INVALID: " + "; ".join(errs)
                self.terminal_screen.append_system_message(msg, is_error=bool(errs))
                return True

        if head == "/provider":
            sub = parts[1].lower() if len(parts) > 1 else "status"
            if sub == "list":
                self.terminal_screen.append_system_message(
                    "PROVIDERS: auto, gemini, openai, groq, ollama",
                    is_error=False,
                )
                return True
            if sub == "status":
                self.terminal_screen.append_system_message(
                    f"ACTIVE PROVIDER={self._brain.active_provider_name.upper()} | "
                    f"MODEL={self._brain.active_model_name or 'UNSET'}",
                    is_error=False,
                )
                return True
            if sub == "set" and len(parts) >= 3:
                target = parts[2].strip().lower()
                try:
                    self._on_provider_combo_changed(target)
                    self.terminal_screen.append_system_message(
                        f"PROVIDER SET TO {self._brain.active_provider_name.upper()} "
                        f"(MODEL={self._brain.active_model_name or 'UNSET'})",
                        is_error=False,
                    )
                except Exception as exc:
                    self.terminal_screen.append_system_message(str(exc), is_error=True)
                return True

        if head == "/model":
            sub = parts[1].lower() if len(parts) > 1 else "show"
            if sub == "show":
                self.terminal_screen.append_system_message(
                    f"ACTIVE MODEL={self._brain.active_model_name or 'UNSET'} "
                    f"(PROVIDER={self._brain.active_provider_name.upper()})",
                    is_error=False,
                )
                return True
            if sub == "set" and len(parts) >= 3:
                model_id = " ".join(parts[2:]).strip()
                if self._brain.active_provider_name == "auto":
                    self.terminal_screen.append_system_message(
                        "Cannot set a single model while provider is AUTO. Use '/provider set <name>' first.",
                        is_error=True,
                    )
                    return True
                self._on_model_combo_changed(model_id)
                self._populate_provider_and_model_controls()
                self.terminal_screen.append_system_message(
                    f"MODEL SET TO '{model_id}' FOR {self._brain.active_provider_name.upper()}",
                    is_error=False,
                )
                return True

        return False

    @Slot(str)
    def _on_worker_approval_requested(self, task_id: str) -> None:
        self.tasks_screen.refresh(select_task_id=task_id)
        self.terminal_screen.append_system_message(
            f"Task {task_id} requires authorization.",
            is_error=False,
        )
        self.footer_center.setText(f"STATUS: TASK {task_id} WAITING FOR APPROVAL")
        if self._task_manager is None:
            return
        try:
            approvals = self._task_manager.list_approvals(task_id)
            pending = [a for a in approvals if getattr(a, "decision", "") == "PENDING"]
            if not pending:
                return
            approval = pending[-1]
            task_rec = self._task_manager.get_task(task_id)
            perm_mode = self._permission_manager.mode if self._permission_manager is not None else ""
            info = parse_approval_request(approval, task=task_rec, permission_mode=perm_mode)

            dialog = AuthorizationDialog(
                task_id=info["task_id"] or task_id,
                operation=info["operation"],
                target_path=info["target_path"],
                exists=info["exists"],
                reason=info["reason"],
                task_name=info["task_name"],
                tool_name=info["tool"],
                description=info["description"],
                risk_level=info["risk_level"],
                permission_mode=info["permission_mode"],
                parent=self,
            )
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            approved = accepted and dialog.decision_choice == "APPROVE_ONCE"
            if dialog.decision_choice == "CANCEL_TASK":
                self._on_task_cancel(task_id)
            self._on_task_approval_decided(approval.id, approved)
            self.settings_screen.refresh_permissions_ui()
        except Exception as exc:
            logging.getLogger("zetro.gui").exception("Approval dialog failed: %s", exc)
            self.terminal_screen.append_system_message(
                f"Approval prompt error ({type(exc).__name__}); denying safely.",
                is_error=True,
            )
            try:
                approvals = self._task_manager.list_approvals(task_id)
                for a in approvals:
                    if getattr(a, "decision", "") == "PENDING":
                        self._on_task_approval_decided(a.id, False)
            except Exception:
                pass

    @Slot(str, str, list)
    def _on_worker_disambiguation_requested(
        self,
        task_id: str,
        requested_path: str,
        candidates: list,
    ) -> None:
        dialog = PathSelectionDialog(
            task_id=task_id,
            requested_path=requested_path,
            candidates=[str(c) for c in candidates],
            parent=self,
        )
        chosen = dialog.selected_path if dialog.exec() == QDialog.DialogCode.Accepted else None
        if self._task_executor is not None:
            self._task_executor.disambiguation_coordinator.resolve(task_id, chosen)

    def _on_task_approval_decided(self, approval_id: int, approved: bool) -> None:
        if self._task_manager is None:
            return
        res = self._task_manager.resolve_approval(approval_id, approved)
        if self._task_executor is not None:
            self._task_executor.approval_coordinator.resolve(approval_id, approved)
        if res is not None:
            if not approved and self._task_executor is None:
                self._task_manager.cancel_task(res.task_id)
            elif approved and self._task_executor is None:
                self._task_manager.transition(
                    res.task_id,
                    TaskStatus.QUEUED,
                    activity="Approved; queued",
                    event_message=f"User approved {res.action_name}",
                )
            self.tasks_screen.refresh(select_task_id=res.task_id)

    @Slot(object)
    def _on_worker_finished(self, response: ProviderResponse) -> None:
        self._play_beep(988, 30)
        self.terminal_screen.set_routing_reason(response.routing_reason)
        self.terminal_screen.append_ai_message(
            response.provider,
            response.model,
            response.content,
        )
        reason_suffix = f" | {response.routing_reason}" if response.routing_reason else ""
        self.footer_center.setText(
            f"STATUS: READY ({response.provider.upper()}{reason_suffix})"
        )
        self._speak_response(response)

    def _on_poll_audio_level(self) -> None:
        """Poll recorder RMS level safely on the GUI thread."""
        if self._recorder.is_recording:
            self.terminal_screen.waveform.set_level(max(0.15, self._recorder.current_level))

    def _on_ptt_clicked(self) -> None:
        """Toggle Push-to-Talk microphone recording."""
        if not self._voice.voice_enabled:
            self.terminal_screen.append_system_message(
                "Voice input is disabled in Settings.", is_error=True
            )
            return

        if self._stt_thread is not None or self._thread is not None:
            return

        if self._voice.continuous_listening_enabled:
            self._stop_continuous_listening()

        if not self._recorder.is_recording:
            try:
                self._recorder.start(self._voice.microphone_device)
            except AudioError as exc:
                self.terminal_screen.append_system_message(str(exc), is_error=True)
                self.terminal_screen.voice_status_label.setText("VOICE: MIC UNAVAILABLE")
                return

            self._level_timer.start()
            self.terminal_screen.mic_button.setText("[ STOP REC ]")
            self.terminal_screen.voice_status_label.setText("VOICE: RECORDING...")
            self.terminal_screen.waveform.set_active(True, 0.35)
        else:
            self._level_timer.stop()
            audio = self._recorder.stop()
            self.terminal_screen.mic_button.setText("[ MIC ]")
            self.terminal_screen.waveform.set_active(False)
            self._start_transcription(audio)

    def _start_transcription(self, audio: object) -> None:
        if self._stt_thread is not None:
            return
        self.terminal_screen.voice_status_label.setText("VOICE: TRANSCRIBING...")
        self.terminal_screen.mic_button.setEnabled(False)

        thread = QThread(self)
        recent_user = tuple(
            m.content for m in self._brain.history if m.role == "user"
        )[-1:]
        worker = TranscriptionWorker(
            self._stt,
            audio,  # type: ignore[arg-type]
            voice_settings=self._voice,
            recent_turns=recent_user,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_transcription_finished)
        worker.error.connect(self._on_transcription_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(self._cleanup_stt_worker)

        self._stt_thread = thread
        self._stt_worker = worker
        thread.start()

    def _on_transcription_finished(self, result: object) -> None:
        if isinstance(result, str):
            # Backward-compatible path if a plain string is emitted
            cleaned = result.strip()
            is_uncertain = False
            telemetry = f"STT: {self._stt.model_size} | {self._stt.backend_label}"
        else:
            res: TranscriptionResult = result  # type: ignore[assignment]
            cleaned = res.text.strip()
            is_uncertain = res.is_uncertain
            corr_flag = "ON" if res.correction_applied else "RAW"
            clip_flag = " | CLIPPED" if res.clipped else ""
            telemetry = (
                f"STT: {res.model_size} | {res.device_used} | "
                f"AUDIO: {res.audio_duration_s:.1f}s | LAT: {res.latency_s:.2f}s | "
                f"CORR: {corr_flag}{clip_flag}"
            )
        self.terminal_screen.set_stt_telemetry(telemetry)

        if not cleaned:
            self.terminal_screen.voice_status_label.setText(
                "LISTENING ACTIVE"
                if self._voice.continuous_listening_enabled
                else "VOICE: NO SPEECH DETECTED"
            )
            return

        if is_uncertain:
            self.terminal_screen.input_field.setText(cleaned)
            self.terminal_screen.input_field.setFocus()
            self.terminal_screen.voice_status_label.setText(
                "VOICE: UNCERTAIN - REVIEW & PRESS ENTER"
            )
            self.terminal_screen.append_system_message(
                f"Low-confidence transcript (review before sending): '{cleaned}'",
                is_error=False,
            )
            return

        now = time.monotonic()
        if (
            self._voice.continuous_listening_enabled
            and cleaned.lower() == self._last_submitted_transcript.lower()
            and (now - self._last_submitted_time) < 4.0
        ):
            return

        self._last_submitted_transcript = cleaned
        self._last_submitted_time = now
        if self._voice.transcript_preview_enabled:
            self.terminal_screen.input_field.setText(cleaned)
            self.terminal_screen.input_field.clear()
        self.terminal_screen.voice_status_label.setText("VOICE: TRANSCRIBED")
        source = "voice_listen" if self._voice.continuous_listening_enabled else "voice_ptt"
        self._on_send_message(cleaned, source=source)

    def _on_transcription_error(self, error_msg: str) -> None:
        self.terminal_screen.append_system_message(error_msg, is_error=True)
        self.terminal_screen.voice_status_label.setText("VOICE: STT ERROR")

    def _cleanup_stt_worker(self) -> None:
        if self._stt_worker is not None:
            self._stt_worker.deleteLater()
            self._stt_worker = None
        if self._stt_thread is not None:
            self._stt_thread.deleteLater()
            self._stt_thread = None
        self.terminal_screen.mic_button.setEnabled(True)

    def _on_continuous_toggled(self) -> None:
        """Explicit user toggle for Continuous Listening mode (off by default)."""
        if not self._voice.voice_enabled:
            self.terminal_screen.append_system_message(
                "Voice input is disabled in Settings.", is_error=True
            )
            return

        if not self._voice.continuous_listening_enabled:
            self._voice.continuous_listening_enabled = True
            self.terminal_screen.listen_button.setText("[ STOP LISTENING ]")
            self.terminal_screen.voice_status_label.setText("LISTENING ACTIVE")
            self._continuous_timer.start()
            self._on_continuous_cycle()
        else:
            self._stop_continuous_listening()

    def _stop_continuous_listening(self) -> None:
        self._voice.continuous_listening_enabled = False
        self._continuous_timer.stop()
        self._level_timer.stop()
        if self._recorder.is_recording:
            self._recorder.stop()
        self.terminal_screen.listen_button.setText("[ LISTEN: OFF ]")
        self.terminal_screen.waveform.set_active(False)
        self.terminal_screen.voice_status_label.setText("VOICE: STANDBY")

    def _on_continuous_cycle(self) -> None:
        """Listen continuously: wait for user to finish speaking, then 3s quiet -> execute."""
        if not self._voice.continuous_listening_enabled:
            return
        # Never capture while AI is replying or ZETRO is speaking its own response
        if (
            self._thread is not None
            or self._stt_thread is not None
            or self._tts_thread is not None
            or self._tts.is_speaking
        ):
            if self._recorder.is_recording:
                self._level_timer.stop()
                self._recorder.stop()
                self.terminal_screen.waveform.set_active(False)
            return

        if not self._recorder.is_recording:
            try:
                self._recorder.start(self._voice.microphone_device)
                self._level_timer.start()
                self.terminal_screen.waveform.set_active(True, 0.25)
                self.terminal_screen.voice_status_label.setText("LISTENING ACTIVE")
            except AudioError as exc:
                self._stop_continuous_listening()
                self.terminal_screen.append_system_message(str(exc), is_error=True)
            return

        # Recording is active: wait for speech, then wait for 3s silence after speech ends
        if self._recorder.has_speech:
            silence = self._recorder.silence_duration()
            if silence >= 0.5:
                self.terminal_screen.voice_status_label.setText(
                    f"VOICE: PAUSE {silence:.1f}s / 3.0s..."
                )
            else:
                self.terminal_screen.voice_status_label.setText("VOICE: SPEAKING DETECTED...")
            if (
                silence >= 3.0
                or self._recorder.recording_duration() >= 60.0
            ):
                self._level_timer.stop()
                audio = self._recorder.stop()
                self.terminal_screen.waveform.set_active(False)
                self._start_transcription(audio)
        else:
            self.terminal_screen.voice_status_label.setText("LISTENING ACTIVE")

    def _speak_response(self, response: ProviderResponse) -> None:
        """Speak the final AI response locally if TTS is enabled and unmuted."""
        if not self._voice.tts_enabled or self._muted:
            return
        resp_id = id(response)
        if self._last_spoken_response_id == resp_id:
            return
        self._last_spoken_response_id = resp_id

        if self._tts_thread is not None:
            self._tts.stop()
            return

        self.terminal_screen.stop_voice_button.setEnabled(True)
        self.terminal_screen.waveform.set_active(True, 0.6)
        self.terminal_screen.voice_status_label.setText("VOICE: SPEAKING...")

        thread = QThread(self)
        worker = TTSWorker(
            self._tts,
            response.content,
            voice_name=self._voice.tts_voice,
            speed=self._voice.speech_speed,
            volume=self._voice.speech_volume,
        )
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_tts_finished)
        worker.error.connect(self._on_tts_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(self._cleanup_tts_worker)

        self._tts_thread = thread
        self._tts_worker = worker
        thread.start()

    def _on_tts_finished(self, _spoken: bool) -> None:
        self.terminal_screen.waveform.set_active(False)
        self.terminal_screen.voice_status_label.setText(
            "LISTENING ACTIVE" if self._voice.continuous_listening_enabled else "VOICE: STANDBY"
        )

    def _on_tts_error(self, error_msg: str) -> None:
        self.terminal_screen.waveform.set_active(False)
        self.terminal_screen.append_system_message(error_msg, is_error=True)

    def _cleanup_tts_worker(self) -> None:
        if self._tts_worker is not None:
            self._tts_worker.deleteLater()
            self._tts_worker = None
        if self._tts_thread is not None:
            self._tts_thread.deleteLater()
            self._tts_thread = None
        self.terminal_screen.stop_voice_button.setEnabled(False)

    def _on_stop_speaking(self) -> None:
        """Immediately halt active TTS playback."""
        self._tts.stop()
        self.agent_control_screen.stop_live_preview()
        try:
            get_shared_browser_engine().close()
        except Exception:
            pass
        self.terminal_screen.waveform.set_active(False)
        self.terminal_screen.stop_voice_button.setEnabled(False)
        self.terminal_screen.voice_status_label.setText(
            "LISTENING ACTIVE" if self._voice.continuous_listening_enabled else "VOICE: STANDBY"
        )

    def _on_mute_toggled(self) -> None:
        """Toggle mute state for spoken responses."""
        self._muted = not self._muted
        self.terminal_screen.mute_button.setText(
            "[ MUTE: ON ]" if self._muted else "[ MUTE: OFF ]"
        )
        if self._muted:
            self._on_stop_speaking()

    @Slot(str)
    def _on_worker_error(self, error_msg: str) -> None:
        self._play_beep(330, 60)
        self.terminal_screen.append_system_message(error_msg, is_error=True)
        self.footer_center.setText(f"STATUS: {error_msg}")

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._thread is not None:
            self._thread.deleteLater()
            self._thread = None
        self._active_task_id = None
        self._active_cancel_event = None
        self.terminal_screen.set_busy(False)
        self.provider_combo.setEnabled(True)
        self._populate_provider_and_model_controls()

    def _on_stop_agent_immediately(self) -> None:
        if self._active_task_id is not None:
            self._on_task_cancel(self._active_task_id)
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure background worker threads, audio streams, and timers stop cleanly."""
        self._closing = True
        self._pending_discovery_mode = None
        if self._config_manager is not None:
            try:
                self._config_manager.save_ui_geometry(self.width(), self.height())
            except Exception:
                pass
        self._clock_timer.stop()
        self._poll_timer.stop()
        self._continuous_timer.stop()
        self._level_timer.stop()
        if self._recorder.is_recording:
            self._recorder.stop()
        self._tts.stop()
        self.agent_control_screen.stop_live_preview()
        try:
            get_shared_browser_engine().close()
        except Exception:
            pass
        self.terminal_screen._cursor_timer.stop()
        self.terminal_screen._spinner_timer.stop()
        self.terminal_screen._typing_timer.stop()
        self.terminal_screen.waveform._anim_timer.stop()
        self.crt_overlay._flicker_timer.stop()
        for thread in (
            self._thread,
            self._discovery_thread,
            self._stt_thread,
            self._tts_thread,
            *(t for t, _ in list(self._conn_threads)),
        ):
            if thread is not None and thread.isRunning():
                thread.quit()
                thread.wait(3000)
        super().closeEvent(event)
