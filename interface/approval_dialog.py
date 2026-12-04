"""RobCo/Pip-Boy modal authorization dialog for protected filesystem operations."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class AuthorizationDialog(QDialog):
    """Modal prompt displayed on the GUI thread when a tool requires approval.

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
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"AUTHORIZATION REQUIRED // {task_id}")
        self.setMinimumWidth(520)
        self.setModal(True)
        self._build_ui(task_id, operation, target_path, exists, reason)

    def _build_ui(
        self,
        task_id: str,
        operation: str,
        target_path: str,
        exists: bool,
        reason: str,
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

        op_label = QLabel(operation.upper())
        op_label.setObjectName("StatusWarn")
        form.addRow("REQUESTED OPERATION:", op_label)

        path_label = QLabel(target_path or "(N/A)")
        path_label.setWordWrap(True)
        form.addRow("TARGET PATH:", path_label)

        status_label = QLabel("EXISTING FILE / DIRECTORY" if exists else "NEW FILE / DIRECTORY")
        form.addRow("TARGET STATUS:", status_label)

        reason_label = QLabel(reason or "Explicit user authorization required.")
        reason_label.setWordWrap(True)
        form.addRow("REASON:", reason_label)

        root.addWidget(panel)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.deny_button = QPushButton("[ DENY ]")
        self.deny_button.setObjectName("DangerButton")
        self.deny_button.clicked.connect(self.reject)

        self.approve_button = QPushButton("[ APPROVE ]")
        self.approve_button.clicked.connect(self.accept)

        btn_row.addWidget(self.deny_button)
        btn_row.addWidget(self.approve_button)
        root.addLayout(btn_row)
