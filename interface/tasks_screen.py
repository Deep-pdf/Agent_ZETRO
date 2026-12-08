"""Fallout-inspired Task Control Center screen for ZETRO."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtCore import QThread, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from interface.worker import FileSearchWorker
from security.permissions import PermissionManager
from tasks.manager import TaskManager
from tasks.models import TaskRecord, TaskStatus
from tools.search_service import invalidate_search_cache


class TasksScreen(QWidget):
    """Mission-control dashboard for persistent tasks, live execution, and reports."""

    create_task_requested = Signal(str)
    pause_requested = Signal(str)
    resume_requested = Signal(str)
    cancel_requested = Signal(str)
    retry_requested = Signal(str)
    delete_requested = Signal(str)
    clear_history_requested = Signal()
    approval_decided = Signal(int, bool)
    status_notice = Signal(str)

    _FILTERS: tuple[str, ...] = (
        "ALL",
        "ACTIVE",
        "QUEUED",
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "ARCHIVED",
    )

    def __init__(
        self,
        task_manager: TaskManager | None,
        parent: QWidget | None = None,
        permission_manager: PermissionManager | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = task_manager
        self._permissions = permission_manager
        self._selected_task_id: str | None = None
        self._search_thread: QThread | None = None
        self._search_worker: FileSearchWorker | None = None
        self._build_ui()
        self.refresh()

    def set_permission_manager(self, permission_manager: PermissionManager) -> None:
        """Attach the live PermissionManager for GUI file searches."""
        self._permissions = permission_manager

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header + Overview counters
        header_frame = QFrame()
        header_frame.setObjectName("PipPanel")
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(12)

        title = QLabel("TASK CONTROL CENTER // ZTRO-01")
        title.setObjectName("SectionBracket")
        header_layout.addWidget(title)
        header_layout.addStretch()

        self.overview_label = QLabel(
            "TOTAL: 0  |  ACTIVE: 0  |  QUEUED: 0  |  COMPLETED: 0  |  FAILED: 0"
        )
        self.overview_label.setObjectName("PromptLabel")
        header_layout.addWidget(self.overview_label)
        root.addWidget(header_frame)

        # Manual creation + Filter + Clear Completed bar
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("PipPanel")
        ctrl_layout = QHBoxLayout(ctrl_frame)
        ctrl_layout.setContentsMargins(10, 6, 10, 6)
        ctrl_layout.setSpacing(8)

        ctrl_layout.addWidget(QLabel("NEW TASK >"))
        self.new_task_input = QLineEdit()
        self.new_task_input.setPlaceholderText("Enter an actionable task to queue & execute...")
        self.new_task_input.returnPressed.connect(self._on_create_clicked)
        ctrl_layout.addWidget(self.new_task_input, stretch=1)

        self.create_button = QPushButton("[ CREATE TASK ]")
        self.create_button.clicked.connect(self._on_create_clicked)
        ctrl_layout.addWidget(self.create_button)

        ctrl_layout.addWidget(QLabel("FILTER:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(list(self._FILTERS))
        self.filter_combo.currentTextChanged.connect(lambda _t: self.refresh())
        ctrl_layout.addWidget(self.filter_combo)

        self.clear_history_button = QPushButton("[ CLEAR HISTORY ]")
        self.clear_history_button.setObjectName("DangerButton")
        self.clear_history_button.clicked.connect(self._on_clear_history)
        ctrl_layout.addWidget(self.clear_history_button)
        root.addWidget(ctrl_frame)

        # Main two-column split: Task List (left) + Details & Live Execution (right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.task_list = QListWidget()
        self.task_list.currentRowChanged.connect(self._on_selection_changed)
        splitter.addWidget(self.task_list)

        detail_panel = QFrame()
        detail_panel.setObjectName("PipPanel")
        detail_layout = QVBoxLayout(detail_panel)
        detail_layout.setContentsMargins(12, 10, 12, 10)
        detail_layout.setSpacing(8)

        self.detail_header = QLabel("SELECT A TASK RECORD")
        self.detail_header.setObjectName("SectionBracket")
        detail_layout.addWidget(self.detail_header)

        self.detail_meta = QLabel("STATUS: ---  |  PROVIDER: ---  |  ELAPSED: --  |  ACTIVITY: ---")
        self.detail_meta.setObjectName("HeaderSubtitle")
        self.detail_meta.setWordWrap(True)
        detail_layout.addWidget(self.detail_meta)

        self.live_status_badge = QLabel("STATUS: STANDBY")
        self.live_status_badge.setObjectName("StatusWarn")
        detail_layout.addWidget(self.live_status_badge)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        detail_layout.addWidget(self.progress_bar)

        # Task action controls
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.pause_button = QPushButton("[ PAUSE ]")
        self.pause_button.clicked.connect(self._on_pause_clicked)
        self.resume_button = QPushButton("[ RESUME ]")
        self.resume_button.clicked.connect(self._on_resume_clicked)
        self.cancel_button = QPushButton("[ CANCEL ]")
        self.cancel_button.setObjectName("DangerButton")
        self.cancel_button.clicked.connect(self._on_cancel_clicked)
        self.retry_button = QPushButton("[ RETRY ]")
        self.retry_button.clicked.connect(self._on_retry_clicked)
        self.copy_report_button = QPushButton("[ COPY REPORT ]")
        self.copy_report_button.clicked.connect(self._on_copy_report)
        self.delete_button = QPushButton("[ DELETE ]")
        self.delete_button.setObjectName("DangerButton")
        self.delete_button.clicked.connect(self._on_delete_clicked)

        for btn in (
            self.pause_button,
            self.resume_button,
            self.cancel_button,
            self.retry_button,
            self.copy_report_button,
            self.delete_button,
        ):
            btn_row.addWidget(btn)
        btn_row.addStretch()
        detail_layout.addLayout(btn_row)

        # Permission approval bar (shown when WAITING FOR APPROVAL)
        self.approval_frame = QFrame()
        self.approval_frame.setObjectName("PipSubPanel")
        app_layout = QHBoxLayout(self.approval_frame)
        app_layout.setContentsMargins(8, 6, 8, 6)
        self.approval_label = QLabel("APPROVAL REQUIRED")
        self.approval_label.setObjectName("StatusWarn")
        app_layout.addWidget(self.approval_label, stretch=1)
        self.approve_button = QPushButton("[ APPROVE ]")
        self.approve_button.clicked.connect(lambda: self._on_approval(True))
        self.deny_button = QPushButton("[ DENY ]")
        self.deny_button.setObjectName("DangerButton")
        self.deny_button.clicked.connect(lambda: self._on_approval(False))
        app_layout.addWidget(self.approve_button)
        app_layout.addWidget(self.deny_button)
        self.approval_frame.setVisible(False)
        detail_layout.addWidget(self.approval_frame)

        # Sub-view switcher: Timeline/Execution vs Final Report vs Execution Plan
        sub_nav = QHBoxLayout()
        sub_nav.setSpacing(6)
        self.timeline_tab_btn = QPushButton("[ LIVE TIMELINE ]")
        self.timeline_tab_btn.clicked.connect(lambda: self.sub_stack.setCurrentIndex(0))
        self.report_tab_btn = QPushButton("[ FINAL REPORT ]")
        self.report_tab_btn.clicked.connect(lambda: self.sub_stack.setCurrentIndex(1))
        self.plan_tab_btn = QPushButton("[ EXECUTION PLAN ]")
        self.plan_tab_btn.clicked.connect(lambda: self.sub_stack.setCurrentIndex(2))
        sub_nav.addWidget(self.timeline_tab_btn)
        sub_nav.addWidget(self.report_tab_btn)
        sub_nav.addWidget(self.plan_tab_btn)
        sub_nav.addStretch()
        detail_layout.addLayout(sub_nav)

        self.sub_stack = QStackedWidget()
        self.timeline_view = QTextEdit()
        self.timeline_view.setReadOnly(True)
        self.timeline_view.setFrameShape(QFrame.Shape.NoFrame)

        self.report_view = QTextEdit()
        self.report_view.setReadOnly(True)
        self.report_view.setFrameShape(QFrame.Shape.NoFrame)

        self.plan_view = QTextEdit()
        self.plan_view.setReadOnly(True)
        self.plan_view.setFrameShape(QFrame.Shape.NoFrame)

        self.sub_stack.addWidget(self.timeline_view)
        self.sub_stack.addWidget(self.report_view)
        self.sub_stack.addWidget(self.plan_view)
        detail_layout.addWidget(self.sub_stack, stretch=1)

        splitter.addWidget(detail_panel)
        splitter.setSizes([360, 620])
        root.addWidget(splitter, stretch=1)

        # Smart File Search panel (non-blocking, cancellable)
        search_panel = QFrame()
        search_panel.setObjectName("PipPanel")
        search_layout = QVBoxLayout(search_panel)
        search_layout.setContentsMargins(10, 8, 10, 8)
        search_layout.setSpacing(6)

        search_bar = QHBoxLayout()
        search_bar.setSpacing(6)
        search_hdr = QLabel("SMART FILE SEARCH >")
        search_hdr.setObjectName("SectionBracket")
        search_bar.addWidget(search_hdr)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Find deep.txt, deep, Python scripts in Downloads, or 'containing report'...")
        self.search_input.returnPressed.connect(self._on_search_clicked)
        search_bar.addWidget(self.search_input, stretch=1)

        self.search_button = QPushButton("[ SEARCH ]")
        self.search_button.clicked.connect(self._on_search_clicked)
        search_bar.addWidget(self.search_button)

        self.search_cancel_button = QPushButton("[ CANCEL ]")
        self.search_cancel_button.setEnabled(False)
        self.search_cancel_button.clicked.connect(self._on_search_cancel_clicked)
        search_bar.addWidget(self.search_cancel_button)

        self.reindex_button = QPushButton("[ REINDEX ]")
        self.reindex_button.clicked.connect(self._on_reindex_clicked)
        search_bar.addWidget(self.reindex_button)

        self.open_folder_button = QPushButton("[ OPEN FOLDER ]")
        self.open_folder_button.setEnabled(False)
        self.open_folder_button.clicked.connect(self._on_open_folder_clicked)
        search_bar.addWidget(self.open_folder_button)
        search_layout.addLayout(search_bar)

        self.search_status_label = QLabel("SCOPE: READY | Enter a filename or natural-language query")
        self.search_status_label.setObjectName("PromptLabel")
        search_layout.addWidget(self.search_status_label)

        self.search_results_list = QListWidget()
        self.search_results_list.setMaximumHeight(130)
        self.search_results_list.currentRowChanged.connect(
            lambda row: self.open_folder_button.setEnabled(row >= 0)
        )
        self.search_results_list.itemDoubleClicked.connect(lambda _item: self._on_open_folder_clicked())
        search_layout.addWidget(self.search_results_list)
        root.addWidget(search_panel)

    def _on_create_clicked(self) -> None:
        text = self.new_task_input.text().strip()
        if not text:
            return
        self.new_task_input.clear()
        self.create_task_requested.emit(text)

    def _on_clear_history(self) -> None:
        if self._manager is None:
            return
        confirm = QMessageBox.question(
            self,
            "CONFIRM CLEAR HISTORY",
            "Permanently delete all task history and reports?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self.clear_history_requested.emit()

    def _on_delete_clicked(self) -> None:
        if not self._selected_task_id or self._manager is None:
            return
        task = self._manager.get_task(self._selected_task_id)
        label = f"{task.id} ({task.status})" if task else self._selected_task_id
        confirm = QMessageBox.question(
            self,
            "CONFIRM DELETE TASK",
            f"Permanently delete task {label}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self.delete_requested.emit(self._selected_task_id)

    def _on_pause_clicked(self) -> None:
        if self._selected_task_id:
            self.pause_requested.emit(self._selected_task_id)

    def _on_resume_clicked(self) -> None:
        if self._selected_task_id:
            self.resume_requested.emit(self._selected_task_id)

    def _on_cancel_clicked(self) -> None:
        if self._selected_task_id:
            self.cancel_requested.emit(self._selected_task_id)

    def _on_retry_clicked(self) -> None:
        if self._selected_task_id:
            self.retry_requested.emit(self._selected_task_id)

    def _on_approval(self, approved: bool) -> None:
        if self._manager is None or not self._selected_task_id:
            return
        pending = [
            a for a in self._manager.list_approvals(self._selected_task_id)
            if a.decision == "PENDING"
        ]
        if pending:
            self.approval_decided.emit(pending[0].id, approved)

    def _on_copy_report(self) -> None:
        text = self.report_view.toPlainText().strip()
        if not text:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self.status_notice.emit("COPIED TASK REPORT TO CLIPBOARD")

    def refresh(self, select_task_id: str | None = None) -> None:
        """Reload overview counts, task list, and selected task details."""
        if select_task_id is not None:
            self._selected_task_id = select_task_id

        if self._manager is None:
            return

        counts = self._manager.get_overview_counts()
        self.overview_label.setText(
            f"TOTAL: {counts['total']}  |  ACTIVE: {counts['active']}  |  "
            f"QUEUED: {counts['queued']}  |  COMPLETED: {counts['completed']}  |  "
            f"FAILED: {counts['failed']}"
        )

        filt = self.filter_combo.currentText()
        tasks = self._manager.list_tasks(status_filter=filt)

        self.task_list.blockSignals(True)
        self.task_list.clear()
        target_row = -1
        for idx, t in enumerate(tasks):
            prog = f"{t.progress_percent}%" if t.progress_percent is not None else "INDET"
            prov = t.provider.upper() if t.provider else "AUTO"
            label = (
                f"[{t.status}] {t.title}\n"
                f"  {t.id} | {prov} | {prog} | {t.created_at} | {t.current_activity}"
            )
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, t.id)
            self.task_list.addItem(item)
            if t.id == self._selected_task_id:
                target_row = idx

        if target_row >= 0:
            self.task_list.setCurrentRow(target_row)
        elif self.task_list.count() > 0:
            self.task_list.setCurrentRow(0)
            self._selected_task_id = self.task_list.item(0).data(Qt.ItemDataRole.UserRole)
        else:
            self._selected_task_id = None
        self.task_list.blockSignals(False)

        self._render_selected_task()

    def _on_selection_changed(self, row: int) -> None:
        item = self.task_list.item(row)
        self._selected_task_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        self._render_selected_task()

    def _render_selected_task(self) -> None:
        if self._manager is None or not self._selected_task_id:
            self.detail_header.setText("NO TASK SELECTED")
            self.detail_meta.setText("STATUS: ---  |  PROVIDER: ---  |  ACTIVITY: ---")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.timeline_view.setPlainText("No task selected.")
            self.report_view.setPlainText("No report available.")
            self.approval_frame.setVisible(False)
            for btn in (
                self.pause_button,
                self.resume_button,
                self.cancel_button,
                self.retry_button,
                self.copy_report_button,
                self.delete_button,
            ):
                btn.setEnabled(False)
            return

        task = self._manager.get_task(self._selected_task_id)
        if task is None:
            return

        self.detail_header.setText(f"{task.id} // {task.title}")
        elapsed_txt = self._format_elapsed(task.started_at, task.completed_at)
        self.detail_meta.setText(
            f"STATUS: {task.status}  |  PROVIDER: {task.provider or 'N/A'} "
            f"({task.model or 'N/A'})  |  ELAPSED: {elapsed_txt}  |  ACTIVITY: {task.current_activity}"
        )
        self.live_status_badge.setText(f"LIVE STATUS: {task.status}")
        badge_obj = (
            "StatusOk"
            if task.status == TaskStatus.COMPLETED
            else ("StatusErr" if task.status in (TaskStatus.FAILED, TaskStatus.CANCELLED) else "StatusWarn")
        )
        if self.live_status_badge.objectName() != badge_obj:
            self.live_status_badge.setObjectName(badge_obj)
            self.live_status_badge.style().unpolish(self.live_status_badge)
            self.live_status_badge.style().polish(self.live_status_badge)

        if task.progress_percent is None and task.status in TaskStatus.ACTIVE_SET:
            self.progress_bar.setRange(0, 0)  # Indeterminate: never fabricate percentages
        elif task.progress_percent is not None:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(task.progress_percent)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)

        # Button enable states wired to Phase 22 cooperative pause/resume/cancel/retry
        is_active = task.status in TaskStatus.ACTIVE_SET
        can_pause = task.status in (
            TaskStatus.ANALYZING,
            TaskStatus.PLANNING,
            TaskStatus.RUNNING,
            TaskStatus.VERIFYING,
            TaskStatus.RECOVERING,
        )
        saved_plan_info = self._manager.get_plan(task.id)
        can_resume = task.status in (TaskStatus.PAUSED, TaskStatus.INTERRUPTED) and saved_plan_info is not None
        self.pause_button.setEnabled(can_pause)
        self.pause_button.setToolTip("Pause task execution safely at the next step boundary.")
        self.resume_button.setEnabled(can_resume)
        self.resume_button.setToolTip("Resume paused or interrupted task from saved checkpoint.")
        self.cancel_button.setEnabled(is_active)
        self.retry_button.setEnabled(
            task.status in (TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.INTERRUPTED)
        )
        self.copy_report_button.setEnabled(bool(task.final_report))
        self.delete_button.setEnabled(True)

        # Approvals
        approvals = self._manager.list_approvals(task.id)
        pending_approvals = [a for a in approvals if a.decision == "PENDING"]
        if pending_approvals:
            a = pending_approvals[0]
            self.approval_label.setText(f"APPROVAL REQUIRED: {a.action_name} ({a.action_detail})")
            self.approval_frame.setVisible(True)
        else:
            self.approval_frame.setVisible(False)

        # Timeline & Live Execution view
        events = self._manager.list_events(task.id)
        timeline_lines = [
            f"DESCRIPTION:\n{task.description}\n",
            f"CREATED: {task.created_at} | STARTED: {task.started_at or 'N/A'} | COMPLETED: {task.completed_at or 'N/A'}\n",
        ]
        if saved_plan_info is not None:
            plan_obj, _ = saved_plan_info
            total_s = len(plan_obj.steps)
            timeline_lines.append("LIVE STEP PROGRESS:")
            for s in plan_obj.steps:
                disp_status = "WAITING" if s.status == "PENDING" else s.status
                timeline_lines.append(f"[{s.step_id}/{total_s}] {s.title} — {disp_status}")
            timeline_lines.append("")
        timeline_lines.extend(
            [
                "EXECUTION TIMELINE:",
                "-" * 40,
            ]
        )
        for ev in events:
            st = f"[{ev.status}] " if ev.status else ""
            timeline_lines.append(f"{ev.created_at} | {ev.event_type:10s} | {st}{ev.message}")
        if task.error_details:
            timeline_lines.append(f"\nERROR DETAILS:\n{task.error_details}")
        self.timeline_view.setPlainText("\n".join(timeline_lines))

        # Final Report view
        if task.final_report:
            self.report_view.setPlainText(task.final_report)
        else:
            self.report_view.setPlainText(
                f"Task {task.id} is currently {task.status}.\nFinal report will be generated when execution finishes."
            )

        # Execution Plan view
        if saved_plan_info is not None:
            plan_obj, ckpt = saved_plan_info
            total_s = len(plan_obj.steps)
            plan_lines = [
                f"OBJECTIVE : {plan_obj.objective}",
                f"CHECKPOINT: Step {ckpt}/{total_s}",
                "-" * 50,
            ]
            for s in plan_obj.steps:
                deps = f" (deps: {s.dependencies})" if s.dependencies else ""
                disp_status = "WAITING" if s.status == "PENDING" else s.status
                plan_lines.append(
                    f"[{s.step_id}/{total_s}] {s.title} — {disp_status}{deps}\n"
                    f"  TOOL   : {s.tool_name} ({s.operation_type})\n"
                    f"  VERIFY : {s.verification_status}  |  ATTEMPTS: {s.attempts}\n"
                    f"  RESULT : {s.result_summary or s.error or 'Waiting'}"
                )
            self.plan_view.setPlainText("\n".join(plan_lines))
        else:
            self.plan_view.setPlainText("No structured execution plan recorded for this task.")

    @staticmethod
    def _format_elapsed(started_at: str | None, completed_at: str | None) -> str:
        if not started_at:
            return "--"
        try:
            start_dt = datetime.strptime(started_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            end_dt = (
                datetime.strptime(completed_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
                if completed_at
                else datetime.now(timezone.utc)
            )
            secs = max(0, int((end_dt - start_dt).total_seconds()))
            mins, rem = divmod(secs, 60)
            return f"{mins:02d}:{rem:02d}"
        except Exception:
            return "--"

    def _on_search_clicked(self, *, use_cache: bool = True) -> None:
        query_text = self.search_input.text().strip()
        if not query_text:
            self.search_status_label.setText("Enter a filename or search query first.")
            return
        if self._search_thread is not None and self._search_thread.isRunning():
            return

        pm = self._permissions or PermissionManager()
        self.search_results_list.clear()
        self.open_folder_button.setEnabled(False)
        self.search_button.setEnabled(False)
        self.search_cancel_button.setEnabled(True)
        scope_mode = "FULL CONTROL" if pm.is_global_scope else "RESTRICTED"
        self.search_status_label.setText(f"SEARCHING ({scope_mode})...")

        thread = QThread(self)
        worker = FileSearchWorker(pm, query_text=query_text, use_cache=use_cache)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_search_progress)
        worker.finished.connect(self._on_search_finished)
        worker.error.connect(self._on_search_error)
        worker.finished.connect(thread.quit)
        worker.error.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._cleanup_search_thread)
        self._search_thread = thread
        self._search_worker = worker
        thread.start()

    def _on_search_cancel_clicked(self) -> None:
        if self._search_worker is not None:
            self._search_worker.cancel()
            self.search_status_label.setText("CANCELLING SEARCH...")

    def _on_reindex_clicked(self) -> None:
        invalidate_search_cache()
        if self.search_input.text().strip():
            self._on_search_clicked(use_cache=False)
        else:
            self.search_status_label.setText("SEARCH INDEX CLEARED | Ready for fresh search")

    def _on_search_progress(self, dirs_scanned: int, files_scanned: int, current_root: str) -> None:
        self.search_status_label.setText(
            f"SCANNING: {current_root} | dirs={dirs_scanned}, files={files_scanned}"
        )

    def _on_search_finished(self, summary) -> None:
        self.search_button.setEnabled(True)
        self.search_cancel_button.setEnabled(False)
        self.search_results_list.clear()
        for item in summary.items:
            row = QListWidgetItem(
                f"{item.path}  [{item.match_type} | {item.size_bytes} B]"
            )
            row.setData(Qt.ItemDataRole.UserRole, item.path)
            self.search_results_list.addItem(row)

        roots_txt = ", ".join(summary.roots_searched[:3]) if summary.roots_searched else "none"
        if summary.cancelled:
            self.search_status_label.setText(
                f"CANCELLED | {len(summary.items)} partial match(es) | dirs={summary.directories_scanned}"
            )
        elif summary.incomplete_search:
            self.search_status_label.setText(
                f"INCOMPLETE ({summary.inaccessible_skipped} skipped) | {len(summary.items)} match(es) | roots: {roots_txt}"
            )
        else:
            self.search_status_label.setText(
                f"DONE | {len(summary.items)} match(es) | dirs={summary.directories_scanned}, files={summary.files_scanned} | roots: {roots_txt}"
            )

    def _on_search_error(self, msg: str) -> None:
        self.search_button.setEnabled(True)
        self.search_cancel_button.setEnabled(False)
        self.search_status_label.setText(f"ERROR: {msg}")

    def _cleanup_search_thread(self) -> None:
        if self._search_thread is not None:
            self._search_thread.deleteLater()
        self._search_thread = None
        self._search_worker = None

    def _on_open_folder_clicked(self) -> None:
        item = self.search_results_list.currentItem()
        if item is None:
            return
        file_path = item.data(Qt.ItemDataRole.UserRole)
        if not file_path:
            return
        parent_dir = str(Path(str(file_path)).parent)
        QDesktopServices.openUrl(QUrl.fromLocalFile(parent_dir))
