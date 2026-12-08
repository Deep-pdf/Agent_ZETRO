"""RobCo/Pip-Boy modal authorization dialog and TaskApproval adapter."""

from __future__ import annotations

import json
from typing import Any

from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from tasks.models import TaskApproval, TaskRecord


def parse_approval_request(
    approval: TaskApproval,
    task: TaskRecord | None = None,
    permission_mode: str = "",
) -> dict[str, Any]:
    """Safely adapt a real TaskApproval model into structured GUI display fields."""
    payload: dict[str, Any] = {}
    raw_detail = getattr(approval, "action_detail", "") or ""
    if isinstance(raw_detail, str) and raw_detail.strip():
        try:
            parsed = json.loads(raw_detail)
            if isinstance(parsed, dict):
                payload = parsed
        except Exception:
            payload = {"reason": raw_detail.strip()}

    action_name = str(getattr(approval, "action_name", "") or "unknown_action")
    tool = str(payload.get("tool") or action_name)
    operation = str(payload.get("operation") or action_name)
    target_path = str(payload.get("path") or payload.get("url") or payload.get("target") or "")
    exists = bool(payload.get("exists", False))
    reason = str(payload.get("reason") or "Authorization required by current permission mode.")
    description = str(payload.get("description") or f"Execute {tool}" + (f" on {target_path}" if target_path else ""))
    risk_level = str(payload.get("risk_level") or ("HIGH" if "SENSITIVE" in operation.upper() else "MEDIUM")).upper()
    task_name = str(getattr(task, "title", "") or payload.get("task_name") or getattr(approval, "task_id", ""))

    return {
        "approval_id": int(getattr(approval, "id", 0)),
        "task_id": str(getattr(approval, "task_id", "")),
        "task_name": task_name,
        "tool": tool,
        "operation": operation,
        "target_path": target_path,
        "exists": exists,
        "description": description,
        "reason": reason,
        "risk_level": risk_level,
        "permission_mode": str(permission_mode or payload.get("permission_mode") or ""),
        "decision": str(getattr(approval, "decision", "PENDING")),
    }


class AuthorizationDialog(QDialog):
    """Modal prompt displayed on the GUI thread when a tool requires approval.

    Supports APPROVE ONCE, DENY, and CANCEL TASK.
    Closing the dialog or pressing Escape always rejects (denies) the request.
    """

    def __init__(
        self,
        task_id: str,
        operation: str,
        target_path: str,
        exists: bool,
        reason: str,
        parent: QWidget | None = None,
        *,
        task_name: str = "",
        tool_name: str = "",
        description: str = "",
        risk_level: str = "",
        permission_mode: str = "",
    ) -> None:
        super().__init__(parent)
        self.decision_choice: str = "DENY"  # "APPROVE_ONCE" | "DENY" | "CANCEL_TASK"
        self.setWindowTitle(f"AUTHORIZATION REQUIRED // {task_id}")
        self.setMinimumWidth(560)
        self.setModal(True)
        self._build_ui(
            task_id=task_id,
            task_name=task_name or task_id,
            tool_name=tool_name or operation,
            operation=operation,
            target_path=target_path,
            exists=exists,
            description=description,
            reason=reason,
            risk_level=risk_level or "MEDIUM",
            permission_mode=permission_mode,
        )

    def _build_ui(
        self,
        *,
        task_id: str,
        task_name: str,
        tool_name: str,
        operation: str,
        target_path: str,
        exists: bool,
        description: str,
        reason: str,
        risk_level: str,
        permission_mode: str,
    ) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QLabel(f"PERMISSION GATE // TASK {task_id}")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        panel = QFrame()
        panel.setObjectName("PipPanel")
        form = QFormLayout(panel)
        form.setContentsMargins(12, 12, 12, 12)
        form.setSpacing(8)

        task_lbl = QLabel(f"{task_name} ({task_id})" if task_name != task_id else task_id)
        task_lbl.setWordWrap(True)
        form.addRow("TASK:", task_lbl)

        op_label = QLabel(f"{tool_name} [{operation.upper()}]" if tool_name != operation else operation.upper())
        op_label.setObjectName("StatusWarn")
        form.addRow("REQUESTED ACTION:", op_label)

        path_label = QLabel(target_path or "(N/A)")
        path_label.setWordWrap(True)
        form.addRow("TARGET URL / ELEMENT / PATH:", path_label)

        if description:
            desc_label = QLabel(description)
            desc_label.setWordWrap(True)
            form.addRow("DESCRIPTION:", desc_label)

        if target_path and not target_path.startswith(("http://", "https://")):
            status_label = QLabel("EXISTING TARGET" if exists else "NEW / UNVERIFIED TARGET")
            form.addRow("TARGET STATUS:", status_label)

        reason_label = QLabel(reason or "Explicit user authorization required.")
        reason_label.setWordWrap(True)
        form.addRow("REASON:", reason_label)

        risk_label = QLabel(risk_level.upper())
        risk_label.setObjectName("StatusWarn")
        form.addRow("RISK LEVEL:", risk_label)

        if permission_mode:
            mode_label = QLabel(permission_mode)
            form.addRow("PERMISSION MODE:", mode_label)

        root.addWidget(panel)

        btn_row = QHBoxLayout()
        btn_row.addStretch()

        self.cancel_task_button = QPushButton("[ CANCEL TASK ]")
        self.cancel_task_button.setObjectName("DangerButton")
        self.cancel_task_button.clicked.connect(self._on_cancel_task)

        self.deny_button = QPushButton("[ DENY ]")
        self.deny_button.setObjectName("DangerButton")
        self.deny_button.clicked.connect(self._on_deny)

        self.approve_button = QPushButton("[ APPROVE ONCE ]")
        self.approve_button.clicked.connect(self._on_approve_once)

        btn_row.addWidget(self.cancel_task_button)
        btn_row.addWidget(self.deny_button)
        btn_row.addWidget(self.approve_button)
        root.addLayout(btn_row)

    def _on_approve_once(self) -> None:
        self.decision_choice = "APPROVE_ONCE"
        self.accept()

    def _on_deny(self) -> None:
        self.decision_choice = "DENY"
        self.reject()

    def _on_cancel_task(self) -> None:
        self.decision_choice = "CANCEL_TASK"
        self.reject()


class PathSelectionDialog(QDialog):
    """Modal disambiguation dialog when SmartPathResolver finds multiple candidates."""

    def __init__(
        self,
        task_id: str,
        requested_path: str,
        candidates: list[str] | tuple[str, ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.selected_path: str | None = None
        self.setWindowTitle(f"DISAMBIGUATE TARGET // {task_id}")
        self.setMinimumWidth(520)
        self.setModal(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QLabel(f"MULTIPLE MATCHES FOR '{requested_path}'")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        info = QLabel("Select the exact target path to proceed, or Cancel to abort safely:")
        info.setWordWrap(True)
        root.addWidget(info)

        self.list_widget = QListWidget()
        self.candidates_list = self.list_widget
        for c in candidates:
            self.list_widget.addItem(c)
        if candidates:
            self.list_widget.setCurrentRow(0)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._accept_current())
        root.addWidget(self.list_widget)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_button = QPushButton("[ CANCEL ]")
        self.cancel_button.setObjectName("DangerButton")
        self.cancel_button.clicked.connect(self.reject)
        self.select_button = QPushButton("[ SELECT TARGET ]")
        self.select_button.clicked.connect(self._accept_current)
        btn_row.addWidget(self.cancel_button)
        btn_row.addWidget(self.select_button)
        root.addLayout(btn_row)

    def _accept_current(self) -> None:
        item = self.list_widget.currentItem()
        if item is None:
            self.reject()
            return
        self.selected_path = item.text()
        self.accept()
