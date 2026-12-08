"""Fallout-inspired Browser Automation Control screen for ZETRO Phase 23."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from browser.engine import BrowserEngine, BrowserStatusSnapshot, get_shared_browser_engine
from browser.security import redact_browser_secrets
from tasks.models import TaskRecord


class _BrowserActionWorker(QThread):
    """Run a single BrowserEngine action off the Qt UI thread."""

    finished_action = Signal(bool, object, str)

    def __init__(self, fn: Callable[[], Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
            self.finished_action.emit(True, res, "")
        except Exception as exc:
            self.finished_action.emit(False, None, redact_browser_secrets(str(exc)))


class BrowserScreen(QWidget):
    """Pip-Boy styled Browser Automation & Web Research monitor."""

    status_message = Signal(str, bool)

    def __init__(
        self,
        browser_engine: BrowserEngine | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = browser_engine or get_shared_browser_engine()
        self._worker: _BrowserActionWorker | None = None
        self._last_screenshot_path: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header frame
        header = QFrame()
        header.setObjectName("panelFrame")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 8, 12, 8)
        hl.setSpacing(10)

        title = QLabel("BROWSER AUTOMATION // PLAYWRIGHT CHROMIUM")
        title.setObjectName("panelHeader")
        hl.addWidget(title)
        hl.addStretch()

        self.session_label = QLabel("SESSION: OFFLINE")
        self.session_label.setObjectName("statusBadge")
        hl.addWidget(self.session_label)

        self.headless_chk = QCheckBox("HEADLESS")
        self.headless_chk.setChecked(self._engine.headless)
        self.headless_chk.toggled.connect(self._on_headless_toggled)
        hl.addWidget(self.headless_chk)

        self.start_btn = QPushButton("START")
        self.start_btn.clicked.connect(self._on_start_clicked)
        hl.addWidget(self.start_btn)

        self.stop_btn = QPushButton("STOP")
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        hl.addWidget(self.stop_btn)

        root.addWidget(header)

        # Navigation & quick-action bar
        nav = QFrame()
        nav.setObjectName("panelFrame")
        nl = QHBoxLayout(nav)
        nl.setContentsMargins(10, 8, 10, 8)
        nl.setSpacing(8)

        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("Enter https:// URL to open or navigate...")
        self.url_input.returnPressed.connect(self._on_go_clicked)
        nl.addWidget(self.url_input, stretch=1)

        self.go_btn = QPushButton("GO")
        self.go_btn.clicked.connect(self._on_go_clicked)
        nl.addWidget(self.go_btn)

        self.read_btn = QPushButton("READ PAGE")
        self.read_btn.clicked.connect(self._on_read_clicked)
        nl.addWidget(self.read_btn)

        self.shot_btn = QPushButton("SCREENSHOT")
        self.shot_btn.clicked.connect(self._on_screenshot_clicked)
        nl.addWidget(self.shot_btn)

        root.addWidget(nav)

        # Active URL + title bar
        info = QFrame()
        info.setObjectName("panelFrame")
        il = QVBoxLayout(info)
        il.setContentsMargins(10, 6, 10, 6)
        il.setSpacing(2)
        self.current_title_label = QLabel("TITLE: (none)")
        self.current_url_label = QLabel("URL: (none)")
        self.current_url_label.setWordWrap(True)
        il.addWidget(self.current_title_label)
        il.addWidget(self.current_url_label)
        root.addWidget(info)

        # Main splitter: Left (Tabs + History) | Right (Screenshot + Page Preview)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_box = QWidget()
        ll = QVBoxLayout(left_box)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(8)

        tabs_lbl = QLabel("OPEN TABS")
        tabs_lbl.setObjectName("panelHeader")
        ll.addWidget(tabs_lbl)

        self.tabs_list = QListWidget()
        self.tabs_list.itemDoubleClicked.connect(self._on_tab_double_clicked)
        ll.addWidget(self.tabs_list, stretch=1)

        hist_lbl = QLabel("BROWSER TASK HISTORY")
        hist_lbl.setObjectName("panelHeader")
        ll.addWidget(hist_lbl)

        self.history_list = QListWidget()
        ll.addWidget(self.history_list, stretch=1)

        splitter.addWidget(left_box)

        right_box = QWidget()
        rl = QVBoxLayout(right_box)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)

        shot_lbl = QLabel("PAGE SCREENSHOT PREVIEW")
        shot_lbl.setObjectName("panelHeader")
        rl.addWidget(shot_lbl)

        self.screenshot_label = QLabel("No screenshot captured yet.")
        self.screenshot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screenshot_label.setMinimumHeight(180)
        self.screenshot_label.setFrameShape(QFrame.Shape.Box)
        rl.addWidget(self.screenshot_label, stretch=1)

        prev_lbl = QLabel("EXTRACTED PAGE TEXT / STATUS")
        prev_lbl.setObjectName("panelHeader")
        rl.addWidget(prev_lbl)

        self.page_preview = QTextEdit()
        self.page_preview.setReadOnly(True)
        self.page_preview.setPlaceholderText("Extracted page text and browser activity appear here...")
        rl.addWidget(self.page_preview, stretch=1)

        splitter.addWidget(right_box)
        splitter.setSizes([360, 640])

        root.addWidget(splitter, stretch=1)

    def _run_bg(
        self,
        fn: Callable[[], Any],
        on_ok: Callable[[Any], None] | None = None,
    ) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.status_message.emit("Browser action already in progress.", True)
            return
        worker = _BrowserActionWorker(fn, self)
        self._worker = worker

        def _done(ok: bool, data: Any, err: str) -> None:
            if not ok:
                self.page_preview.setPlainText(f"[BROWSER ERROR] {err}")
                self.status_message.emit(f"Browser error: {err}", True)
            else:
                if on_ok is not None:
                    on_ok(data)
            self.refresh_from_engine()

        worker.finished_action.connect(_done)
        worker.start()

    def _on_headless_toggled(self, checked: bool) -> None:
        self._engine.set_headless(bool(checked))
        self.refresh_from_engine()

    def _on_start_clicked(self) -> None:
        headless = self.headless_chk.isChecked()
        url = self.url_input.text().strip() or None
        self._run_bg(
            lambda: self._engine.open(headless=headless, url=url),
            on_ok=lambda data: self.status_message.emit(
                f"Browser session started ({'headless' if headless else 'visible'}).",
                False,
            ),
        )

    def _on_stop_clicked(self) -> None:
        self._run_bg(
            lambda: self._engine.close(),
            on_ok=lambda _d: self.status_message.emit("Browser session stopped.", False),
        )

    def _on_go_clicked(self) -> None:
        url = self.url_input.text().strip()
        if not url:
            return
        headless = self.headless_chk.isChecked()

        def _go() -> dict[str, Any]:
            snap = self._engine.status_snapshot()
            if not snap.running:
                return self._engine.open(headless=headless, url=url)
            return self._engine.navigate(url)

        self._run_bg(
            _go,
            on_ok=lambda data: self.status_message.emit(
                f"Loaded {data.get('url', url)}",
                False,
            ),
        )

    def _on_read_clicked(self) -> None:
        self._run_bg(
            lambda: self._engine.read_page(max_chars=8000),
            on_ok=lambda data: self.page_preview.setPlainText(
                f"TITLE: {data.get('title', '')}\nURL: {data.get('url', '')}\n\n{data.get('text', '')}"
            ),
        )

    def _on_screenshot_clicked(self) -> None:
        import tempfile
        import time

        shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
        shot_dir.mkdir(parents=True, exist_ok=True)
        out_path = shot_dir / f"gui_shot_{int(time.time() * 1000)}.png"

        def _on_shot(data: dict[str, Any]) -> None:
            path_str = str(data.get("screenshot_path", ""))
            if path_str:
                self.set_screenshot_preview(path_str)
                self.status_message.emit(f"Screenshot captured: {path_str}", False)

        self._run_bg(lambda: self._engine.take_screenshot(str(out_path)), on_ok=_on_shot)

    def _on_tab_double_clicked(self, item: QListWidgetItem) -> None:
        tab_id = item.data(Qt.ItemDataRole.UserRole)
        if tab_id:
            self._run_bg(lambda: self._engine.switch_tab(str(tab_id)))

    def set_screenshot_preview(self, image_path: str) -> None:
        self._last_screenshot_path = image_path
        p = Path(image_path)
        if not p.is_file():
            return
        pix = QPixmap(str(p))
        if not pix.isNull():
            scaled = pix.scaled(
                520,
                280,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.screenshot_label.setPixmap(scaled)

    def refresh_from_engine(
        self,
        task_history: list[TaskRecord] | None = None,
    ) -> None:
        """Update status, URL/title, open tabs, and browser task history without blocking."""
        snap: BrowserStatusSnapshot = self._engine.status_snapshot()
        mode = "HEADLESS" if snap.headless else "VISIBLE"
        state = "ACTIVE" if snap.running else "OFFLINE"
        self.session_label.setText(f"SESSION: {state} | {mode}")
        self.current_title_label.setText(f"TITLE: {snap.title or '(none)'}")
        self.current_url_label.setText(f"URL: {snap.url or '(none)'}")

        self.tabs_list.clear()
        for t in snap.tabs:
            marker = "* " if t.active else "  "
            label = f"{marker}[{t.tab_id}] {t.title or '(untitled)'} - {t.url}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, t.tab_id)
            self.tabs_list.addItem(item)

        if task_history is not None:
            self.history_list.clear()
            for task in task_history:
                low_req = (task.original_request or "").lower()
                if any(
                    w in low_req
                    for w in ("browser", "http://", "https://", "website", "webpage", "research", "search for")
                ):
                    self.history_list.addItem(
                        f"[{task.status.value}] {task.title} ({task.progress_percent}%)"
                    )
