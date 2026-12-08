"""Fallout-inspired AGENT CONTROL screen for ZETRO Phase 23.1."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any, Callable

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from browser.controller import BrowserController
from browser.engine import BrowserEngine, BrowserStatusSnapshot, get_shared_browser_engine
from browser.security import redact_browser_secrets
from config.config_manager import BrowserConfigSettings, ConfigManager
from tasks.models import PlanStep, StepStatus, TaskPlan, TaskRecord


class _AgentBrowserWorker(QThread):
    """Run a BrowserController operation off the Qt UI thread."""

    finished_op = Signal(bool, object, str)

    def __init__(self, fn: Callable[[], Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_op.emit(True, res, "")
        except Exception as exc:
            self.finished_op.emit(False, None, redact_browser_secrets(str(exc)))


class AgentControlScreen(QWidget):
    """Pip-Boy AGENT CONTROL cockpit for the dedicated visible browser & agent pointer."""

    status_message = Signal(str, bool)
    start_task_requested = Signal(str)
    pause_task_requested = Signal(str)
    resume_task_requested = Signal(str)
    stop_immediately_requested = Signal()

    def __init__(
        self,
        browser_engine: BrowserEngine | None = None,
        config_manager: ConfigManager | None = None,
        router: Any | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = browser_engine or get_shared_browser_engine()
        self._controller = BrowserController(self._engine)
        self._config_manager = config_manager
        self._router = router
        self._worker: _AgentBrowserWorker | None = None
        self._shot_worker: _AgentBrowserWorker | None = None
        self._active_task_id: str | None = None
        self._last_shot_path: str = ""

        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self._on_auto_refresh_tick)

        self._build_ui()
        self._load_config_into_ui()
        self.refresh_from_engine()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # A. Browser Session Header
        sess_frame = QFrame()
        sess_frame.setObjectName("PipPanel")
        sl = QHBoxLayout(sess_frame)
        sl.setContentsMargins(10, 8, 10, 8)
        sl.setSpacing(8)

        hdr = QLabel("AGENT CONTROL // DEDICATED VISIBLE BROWSER")
        hdr.setObjectName("PanelHeader")
        sl.addWidget(hdr)
        sl.addStretch()

        self.conn_status_label = QLabel("BROWSER: OFFLINE | VISIBLE")
        self.conn_status_label.setObjectName("StatusWarn")
        sl.addWidget(self.conn_status_label)

        self.start_browser_btn = QPushButton("[ START BROWSER ]")
        self.start_browser_btn.clicked.connect(self._on_start_browser)
        sl.addWidget(self.start_browser_btn)

        self.stop_browser_btn = QPushButton("[ STOP BROWSER ]")
        self.stop_browser_btn.clicked.connect(self._on_stop_browser)
        sl.addWidget(self.stop_browser_btn)
        root.addWidget(sess_frame)

        # B. Browser Controls Bar
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("PipPanel")
        cl = QHBoxLayout(ctrl_frame)
        cl.setContentsMargins(10, 6, 10, 6)
        cl.setSpacing(6)

        self.back_btn = QPushButton("BACK")
        self.back_btn.clicked.connect(lambda: self._run_bg(self._controller.go_back))
        cl.addWidget(self.back_btn)

        self.forward_btn = QPushButton("FWD")
        self.forward_btn.clicked.connect(lambda: self._run_bg(self._controller.go_forward))
        cl.addWidget(self.forward_btn)

        self.refresh_btn = QPushButton("REFRESH")
        self.refresh_btn.clicked.connect(lambda: self._run_bg(self._controller.refresh_page))
        cl.addWidget(self.refresh_btn)

        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("Navigate dedicated browser to https://...")
        self.url_input.returnPressed.connect(self._on_navigate_clicked)
        cl.addWidget(self.url_input, stretch=1)

        self.go_btn = QPushButton("GO")
        self.go_btn.clicked.connect(self._on_navigate_clicked)
        cl.addWidget(self.go_btn)

        self.new_tab_btn = QPushButton("+ TAB")
        self.new_tab_btn.clicked.connect(lambda: self._run_bg(lambda: self._controller.new_tab("")))
        cl.addWidget(self.new_tab_btn)

        self.close_tab_btn = QPushButton("- TAB")
        self.close_tab_btn.clicked.connect(lambda: self._run_bg(lambda: self._controller.close_tab(-1)))
        cl.addWidget(self.close_tab_btn)

        self.tab_combo = QComboBox()
        self.tab_combo.setMinimumWidth(180)
        self.tab_combo.activated.connect(self._on_tab_selected)
        cl.addWidget(self.tab_combo)
        root.addWidget(ctrl_frame)

        # C. Agent Controls Bar
        agent_frame = QFrame()
        agent_frame.setObjectName("PipPanel")
        al = QHBoxLayout(agent_frame)
        al.setContentsMargins(10, 6, 10, 6)
        al.setSpacing(6)

        self.task_input = QLineEdit()
        self.task_input.setPlaceholderText("Enter browser task (e.g. Open Google, search for Python tutorials...)")
        self.task_input.returnPressed.connect(self._on_start_task)
        al.addWidget(self.task_input, stretch=1)

        self.start_task_btn = QPushButton("[ START TASK ]")
        self.start_task_btn.clicked.connect(self._on_start_task)
        al.addWidget(self.start_task_btn)

        self.pause_btn = QPushButton("PAUSE")
        self.pause_btn.clicked.connect(self._on_pause_task)
        al.addWidget(self.pause_btn)

        self.resume_btn = QPushButton("RESUME")
        self.resume_btn.clicked.connect(self._on_resume_task)
        al.addWidget(self.resume_btn)

        self.emergency_stop_btn = QPushButton("[ STOP IMMEDIATELY ]")
        self.emergency_stop_btn.clicked.connect(self._on_stop_immediately)
        al.addWidget(self.emergency_stop_btn)
        root.addWidget(agent_frame)

        # C2. Visual Control Quick Bar
        vis_bar = QFrame()
        vis_bar.setObjectName("PipPanel")
        vl = QHBoxLayout(vis_bar)
        vl.setContentsMargins(10, 5, 10, 5)
        vl.setSpacing(6)

        self.capture_btn = QPushButton("CAPTURE SCREENSHOT")
        self.capture_btn.clicked.connect(self._on_capture_screenshot)
        vl.addWidget(self.capture_btn)

        self.test_vision_btn = QPushButton("TEST VISION")
        self.test_vision_btn.clicked.connect(self._on_test_vision)
        vl.addWidget(self.test_vision_btn)

        self.show_ptr_btn = QPushButton("SHOW POINTER")
        self.show_ptr_btn.clicked.connect(lambda: self._toggle_pointer(True))
        vl.addWidget(self.show_ptr_btn)

        self.hide_ptr_btn = QPushButton("HIDE POINTER")
        self.hide_ptr_btn.clicked.connect(lambda: self._toggle_pointer(False))
        vl.addWidget(self.hide_ptr_btn)

        self.vision_status_label = QLabel("VISION: READY")
        vl.addWidget(self.vision_status_label)
        vl.addStretch()
        root.addWidget(vis_bar)

        # Main Splitter: Left (Visual Feedback + Preview) | Right (Steps + Settings)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # D. Visual Feedback Panel
        left_w = QWidget()
        ll = QVBoxLayout(left_w)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)

        self.title_label = QLabel("PAGE TITLE: (none)")
        self.url_label = QLabel("URL: (none)")
        self.url_label.setWordWrap(True)
        self.pointer_label = QLabel("POINTER: (640, 400) | STATE: idle | OVERLAY: ACTIVE")
        self.action_label = QLabel("CURRENT ACTION: Idle  |  LAST: (none)")
        self.obs_telemetry_label = QLabel("OBSERVATION: DOM+AX | ELEMENTS: 0 | RECOVERY: 0")
        self.vision_detail_label = QLabel("TARGET: (none) | COORDS: (-, -) | CONF: - | SHOT: -")
        self.error_label = QLabel("ERRORS: None")

        for lbl in (
            self.title_label,
            self.url_label,
            self.pointer_label,
            self.action_label,
            self.obs_telemetry_label,
            self.vision_detail_label,
            self.error_label,
        ):
            ll.addWidget(lbl)

        self.preview_label = QLabel("Live browser preview will appear here when running.")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(240)
        self.preview_label.setFrameShape(QFrame.Shape.Box)
        ll.addWidget(self.preview_label, stretch=1)
        splitter.addWidget(left_w)

        # Right: Execution Steps + E. Settings
        right_w = QWidget()
        rl = QVBoxLayout(right_w)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)

        self.current_step_label = QLabel("CURRENT STEP: (none)")
        rl.addWidget(self.current_step_label)

        rl.addWidget(QLabel("COMPLETED STEPS"))
        self.completed_steps_list = QListWidget()
        rl.addWidget(self.completed_steps_list, stretch=1)

        rl.addWidget(QLabel("PENDING STEPS"))
        self.pending_steps_list = QListWidget()
        rl.addWidget(self.pending_steps_list, stretch=1)

        # E. Settings Panel
        cfg_frame = QFrame()
        cfg_frame.setObjectName("PipPanel")
        fl = QFormLayout(cfg_frame)
        fl.setContentsMargins(10, 8, 10, 8)
        fl.setSpacing(6)

        self.show_pointer_chk = QCheckBox("Show Agent Pointer Overlay")
        self.show_pointer_chk.setChecked(True)
        fl.addRow("AGENT POINTER:", self.show_pointer_chk)

        self.click_effects_chk = QCheckBox("Show Click Effects")
        self.click_effects_chk.setChecked(True)
        fl.addRow("CLICK EFFECTS:", self.click_effects_chk)

        self.pointer_trail_chk = QCheckBox("Show Pointer Trail")
        self.pointer_trail_chk.setChecked(True)
        fl.addRow("POINTER TRAIL:", self.pointer_trail_chk)

        self.vision_provider_combo = QComboBox()
        self.vision_provider_combo.addItems(["auto", "gemini", "ollama", "openai"])
        fl.addRow("VISION PROVIDER:", self.vision_provider_combo)

        self.pointer_speed_combo = QComboBox()
        self.pointer_speed_combo.addItems(["slow", "normal", "fast"])
        self.pointer_speed_combo.setCurrentText("normal")
        fl.addRow("POINTER SPEED:", self.pointer_speed_combo)

        self.window_mode_combo = QComboBox()
        self.window_mode_combo.addItems(["Visible", "Headless"])
        fl.addRow("WINDOW MODE:", self.window_mode_combo)

        self.browser_combo = QComboBox()
        self.browser_combo.addItems(["chrome_profile", "chromium", "firefox", "webkit", "chrome_cdp", "edge_cdp"])
        fl.addRow("BROWSER ENGINE:", self.browser_combo)

        self.session_combo = QComboBox()
        self.session_combo.addItems(["isolated", "persistent"])
        fl.addRow("SESSION MODE:", self.session_combo)

        self.vision_enabled_chk = QCheckBox("Enable Vision Region Fallback")
        self.vision_enabled_chk.setChecked(True)
        fl.addRow("VISION ENGINE:", self.vision_enabled_chk)

        self.ocr_enabled_chk = QCheckBox("Enable Local OCR Recognition")
        self.ocr_enabled_chk.setChecked(True)
        fl.addRow("LOCAL OCR:", self.ocr_enabled_chk)

        self.startup_mode_combo = QComboBox()
        self.startup_mode_combo.addItems(["on_demand", "auto_start"])
        fl.addRow("STARTUP MODE:", self.startup_mode_combo)

        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(2000, 60000)
        self.timeout_spin.setSingleStep(1000)
        self.timeout_spin.setValue(12000)
        fl.addRow("NAV TIMEOUT (ms):", self.timeout_spin)

        self.refresh_spin = QSpinBox()
        self.refresh_spin.setRange(400, 15000)
        self.refresh_spin.setSingleStep(250)
        self.refresh_spin.setValue(1500)
        fl.addRow("PREVIEW REFRESH (ms):", self.refresh_spin)

        self.save_cfg_btn = QPushButton("[ SAVE BROWSER SETTINGS ]")
        self.save_cfg_btn.clicked.connect(self._on_save_settings)
        fl.addRow(self.save_cfg_btn)

        rl.addWidget(cfg_frame)
        splitter.addWidget(right_w)
        splitter.setSizes([580, 440])
        root.addWidget(splitter, stretch=1)

    def _load_config_into_ui(self) -> None:
        if self._config_manager is None:
            return
        cfg = self._config_manager.to_browser_settings()
        self.show_pointer_chk.setChecked(cfg.agent_pointer_enabled)
        self.pointer_speed_combo.setCurrentText(cfg.pointer_animation_speed)
        self.window_mode_combo.setCurrentText("Visible" if cfg.visible_browser_enabled else "Headless")
        self.startup_mode_combo.setCurrentText(cfg.browser_startup_mode)
        self.timeout_spin.setValue(cfg.navigation_timeout_ms)
        self.refresh_spin.setValue(cfg.screenshot_refresh_interval_ms)
        self.browser_combo.setCurrentText(cfg.selected_browser)
        self.session_combo.setCurrentText(cfg.default_browser_session)
        self.vision_enabled_chk.setChecked(cfg.vision_enabled)
        self.ocr_enabled_chk.setChecked(cfg.ocr_enabled)
        self.click_effects_chk.setChecked(cfg.show_click_effects)
        self.pointer_trail_chk.setChecked(cfg.show_pointer_trail)
        self.vision_provider_combo.setCurrentText(cfg.vision_provider)
        self._apply_settings_to_engine(cfg)

    def _apply_settings_to_engine(self, cfg: BrowserConfigSettings) -> None:
        self._engine.set_pointer_speed(cfg.pointer_animation_speed)
        self._engine.set_timeout_ms(cfg.navigation_timeout_ms)
        self._engine.set_pointer_effects(
            show_click_effects=cfg.show_click_effects,
            show_trail=cfg.show_pointer_trail,
        )
        self._engine._vision_enabled = cfg.vision_enabled
        self._engine._ocr_enabled = cfg.ocr_enabled
        if not self._engine.status_snapshot().running:
            self._engine._headless = not cfg.visible_browser_enabled
            self._engine._pointer_enabled = cfg.agent_pointer_enabled
            self._engine._browser_type = cfg.selected_browser
            self._engine.set_session_config(
                session_name=cfg.default_browser_session,
                profile_dir=cfg.profile_dir,
                cdp_url=cfg.cdp_url,
            )
        if self._refresh_timer.isActive():
            self._refresh_timer.setInterval(cfg.screenshot_refresh_interval_ms)

    def _on_save_settings(self) -> None:
        visible = self.window_mode_combo.currentText() == "Visible"
        speed = self.pointer_speed_combo.currentText()
        ptr_enabled = self.show_pointer_chk.isChecked()
        startup = self.startup_mode_combo.currentText()
        timeout_ms = self.timeout_spin.value()
        refresh_ms = self.refresh_spin.value()

        existing = (
            self._config_manager.to_browser_settings()
            if self._config_manager is not None
            else BrowserConfigSettings()
        )
        updated = BrowserConfigSettings(
            browser_enabled=existing.browser_enabled,
            browser_executable=existing.browser_executable,
            browser_startup_mode=startup,
            visible_browser_enabled=visible,
            agent_pointer_enabled=ptr_enabled,
            pointer_animation_speed=speed,
            screenshot_refresh_interval_ms=refresh_ms,
            navigation_timeout_ms=timeout_ms,
            default_browser_session=self.session_combo.currentText(),
            download_directory=existing.download_directory,
            selected_browser=self.browser_combo.currentText(),
            profile_dir=existing.profile_dir,
            cdp_url=existing.cdp_url,
            vision_enabled=self.vision_enabled_chk.isChecked(),
            ocr_enabled=self.ocr_enabled_chk.isChecked(),
            vision_provider=self.vision_provider_combo.currentText(),
            show_click_effects=self.click_effects_chk.isChecked(),
            show_pointer_trail=self.pointer_trail_chk.isChecked(),
        )
        if self._config_manager is not None:
            self._config_manager.save_browser_settings(updated)
        self._apply_settings_to_engine(updated)
        if self._engine.status_snapshot().running:
            self._run_bg(lambda: self._engine.set_pointer_enabled(ptr_enabled))
        self.status_message.emit("Browser settings saved.", False)

    def _run_bg(self, fn: Callable[[], Any], on_ok: Callable[[Any], None] | None = None) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.status_message.emit("Browser action already in progress.", True)
            return
        worker = _AgentBrowserWorker(fn, self)
        self._worker = worker

        def _done(ok: bool, data: Any, err: str) -> None:
            if not ok:
                self.error_label.setText(f"ERRORS: {err}")
                self.status_message.emit(f"Browser error: {err}", True)
            else:
                self.error_label.setText("ERRORS: None")
                if on_ok is not None:
                    on_ok(data)
            self.refresh_from_engine()

        worker.finished_op.connect(_done)
        worker.start()

    def _toggle_pointer(self, enabled: bool) -> None:
        self.show_pointer_chk.setChecked(enabled)
        self._engine._pointer_enabled = enabled
        if self._engine.status_snapshot().running:
            self._run_bg(lambda: self._engine.set_pointer_enabled(enabled))
        else:
            self.refresh_from_engine()

    def _on_capture_screenshot(self) -> None:
        def _cap() -> dict[str, Any]:
            art = self._engine.capture_viewport_screenshot(action_step="gui_manual")
            return art.to_dict()

        def _done(data: dict[str, Any]) -> None:
            path = str(data.get("file_path", ""))
            if path:
                self._render_preview_pixmap(path)
            self.vision_detail_label.setText(
                f"TARGET: (manual capture) | COORDS: (-, -) | CONF: - | SHOT: {data.get('capture_timestamp', '-')}"
            )

        self._run_bg(_cap, on_ok=_done)

    def _on_test_vision(self) -> None:
        from browser.visual_reasoner import VisualReasoningEngine

        if self._router is None:
            self.vision_status_label.setText("VISION: NO ROUTER ATTACHED")
            return

        def _run_v() -> dict[str, Any]:
            art = self._engine.capture_viewport_screenshot(action_step="gui_test_vision")
            reasoner = VisualReasoningEngine(self._router, self._engine.screenshot_engine)
            res = reasoner.analyze_viewport(
                task_objective="Identify the primary visible interactive controls and text on this page.",
                artifact=art,
                preferred_provider=self.vision_provider_combo.currentText(),
            )
            return {"art": art.to_dict(), "res": res}

        def _done(payload: dict[str, Any]) -> None:
            art = payload["art"]
            res = payload["res"]
            if art.get("file_path"):
                self._render_preview_pixmap(str(art["file_path"]))
            if not res.success or res.decision is None:
                self.vision_status_label.setText(f"VISION: {res.error}")
                return
            d = res.decision
            self.vision_status_label.setText(
                f"VISION: {res.provider_name.upper()} ({res.model_name}) | {res.duration_ms}ms"
            )
            self.vision_detail_label.setText(
                f"TARGET: {d.identified_target or d.target_type} | COORDS: ({res.viewport_x}, {res.viewport_y}) | CONF: {d.confidence:.2f} | SHOT: {art.get('capture_timestamp', '-')}"
            )

        self._run_bg(_run_v, on_ok=_done)

    def _on_start_browser(self) -> None:
        visible = self.window_mode_combo.currentText() == "Visible"
        url = self.url_input.text().strip()
        self._run_bg(
            lambda: self._controller.open_browser(url=url, visible=visible),
            on_ok=lambda _d: self.start_live_preview(),
        )

    def _on_stop_browser(self) -> None:
        self._refresh_timer.stop()
        self._run_bg(self._controller.close_browser)

    def _on_navigate_clicked(self) -> None:
        url = self.url_input.text().strip()
        if not url:
            return
        visible = self.window_mode_combo.currentText() == "Visible"

        def _nav() -> dict[str, Any]:
            if not self._engine.status_snapshot().running:
                return self._controller.open_browser(url=url, visible=visible)
            return self._controller.navigate(url)

        self._run_bg(_nav, on_ok=lambda _d: self.start_live_preview())

    def _on_tab_selected(self, index: int) -> None:
        tab_id = self.tab_combo.itemData(index)
        if tab_id is not None:
            self._run_bg(lambda: self._controller.switch_tab(int(tab_id)))

    def _on_start_task(self) -> None:
        text = self.task_input.text().strip()
        if text:
            self.start_task_requested.emit(text)

    def _on_pause_task(self) -> None:
        if self._active_task_id:
            self.pause_task_requested.emit(self._active_task_id)

    def _on_resume_task(self) -> None:
        if self._active_task_id:
            self.resume_task_requested.emit(self._active_task_id)

    def _on_stop_immediately(self) -> None:
        self._refresh_timer.stop()
        self.stop_immediately_requested.emit()
        self._run_bg(self._controller.close_browser)

    def start_live_preview(self) -> None:
        interval = max(400, int(self.refresh_spin.value()))
        if not self._refresh_timer.isActive():
            self._refresh_timer.start(interval)

    def stop_live_preview(self) -> None:
        self._refresh_timer.stop()

    def _on_auto_refresh_tick(self) -> None:
        snap = self._engine.status_snapshot()
        if not snap.running:
            self._refresh_timer.stop()
            self.refresh_from_engine()
            return
        if self._shot_worker is not None and self._shot_worker.isRunning():
            return

        shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
        shot_dir.mkdir(parents=True, exist_ok=True)
        out_path = shot_dir / "agent_live_preview.png"

        worker = _AgentBrowserWorker(lambda: self._controller.take_screenshot(str(out_path)), self)
        self._shot_worker = worker

        def _done(ok: bool, data: Any, _err: str) -> None:
            if ok and isinstance(data, dict) and data.get("screenshot_path"):
                self._render_preview_pixmap(str(data["screenshot_path"]))
            self.refresh_from_engine()

        worker.finished_op.connect(_done)
        worker.start()

    def _render_preview_pixmap(self, image_path: str) -> None:
        p = Path(image_path)
        if not p.is_file():
            return
        pix = QPixmap(str(p))
        if pix.isNull():
            return
        snap = self._engine.status_snapshot()
        # Draw synchronized GUI fallback cursor reticle if pointer enabled (always accurate even under strict CSP)
        if snap.pointer_enabled:
            painter = QPainter(pix)
            pen = QPen(QColor("#33ff66"), 3)
            painter.setPen(pen)
            px, py = int(snap.pointer_x), int(snap.pointer_y)
            painter.drawEllipse(px - 10, py - 10, 20, 20)
            painter.drawLine(px - 16, py, px + 16, py)
            painter.drawLine(px, py - 16, px, py + 16)
            painter.end()

        scaled = pix.scaled(
            540,
            320,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled)
        self._last_shot_path = image_path

    def refresh_from_engine(
        self,
        active_task: TaskRecord | None = None,
        plan: TaskPlan | None = None,
    ) -> None:
        snap: BrowserStatusSnapshot = self._engine.status_snapshot()
        state = "ACTIVE" if snap.running else "OFFLINE"
        mode = "HEADLESS" if snap.headless else "VISIBLE"
        self.conn_status_label.setText(f"BROWSER: {snap.browser_type.upper()} | {state} | {mode} | {snap.session_name}")
        self.title_label.setText(f"PAGE TITLE: {snap.title or '(none)'}")
        self.url_label.setText(f"URL: {snap.url or '(none)'}")

        overlay_mode = "GUI-FALLBACK (CSP)" if snap.csp_fallback else ("OVERLAY ACTIVE" if snap.pointer_enabled else "DISABLED")
        self.pointer_label.setText(
            f"POINTER: ({int(snap.pointer_x)}, {int(snap.pointer_y)}) | STATE: {snap.pointer_state} | {overlay_mode}"
        )
        self.action_label.setText(
            f"CURRENT ACTION: {snap.current_action or 'Idle'}  |  LAST: {snap.last_action or '(none)'}"
        )
        self.obs_telemetry_label.setText(
            f"OBSERVATION: {snap.observation_mode} | ELEMENTS: {snap.detected_elements_count} | RECOVERY: {snap.recovery_attempts}"
        )
        if snap.last_error:
            self.error_label.setText(f"ERRORS: {snap.last_error}")

        self.tab_combo.blockSignals(True)
        self.tab_combo.clear()
        active_combo_idx = -1
        for i, t in enumerate(snap.tabs):
            self.tab_combo.addItem(f"[{t.tab_id}] {t.title or '(untitled)'}", t.tab_id)
            if t.active:
                active_combo_idx = i
        if active_combo_idx >= 0:
            self.tab_combo.setCurrentIndex(active_combo_idx)
        self.tab_combo.blockSignals(False)

        if active_task is not None:
            self._active_task_id = active_task.id
            self.current_step_label.setText(
                f"CURRENT STEP: {active_task.current_activity or active_task.status.value}"
            )
        if plan is not None:
            self.completed_steps_list.clear()
            self.pending_steps_list.clear()
            for step in plan.steps:
                label = f"Step {step.step_id}: {step.title} [{step.tool_name}]"
                if step.status == StepStatus.COMPLETED:
                    self.completed_steps_list.addItem(label)
                else:
                    self.pending_steps_list.addItem(label)
