"""RobCo/Pip-Boy modal authorization dialog for protected filesystem operations."""

from __future__ import annotations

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
        self.setWindowTitle(f"PATH DISAMBIGUATION // {task_id}")
        self.setMinimumWidth(560)
        self.setModal(True)
        self._candidates = list(candidates)
        self._build_ui(task_id, requested_path)

    def _build_ui(self, task_id: str, requested_path: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        header = QLabel(f"AMBIGUOUS TARGET // TASK {task_id}")
        header.setObjectName("SectionBracket")
        root.addWidget(header)

        info = QLabel(
            f"Multiple matching filesystem paths were found for:\n{requested_path}\n\n"
            "Select the exact target path to proceed, or Cancel to abort safely."
        )
        info.setWordWrap(True)
        root.addWidget(info)

        self.candidates_list = QListWidget()
        for cand in self._candidates:
            self.candidates_list.addItem(cand)
        if self._candidates:
            self.candidates_list.setCurrentRow(0)
        self.candidates_list.itemDoubleClicked.connect(lambda _item: self.accept())
        root.addWidget(self.candidates_list)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_button = QPushButton("[ CANCEL ]")
        self.cancel_button.setObjectName("DangerButton")
        self.cancel_button.clicked.connect(self.reject)

        self.select_button = QPushButton("[ SELECT TARGET ]")
        self.select_button.clicked.connect(self.accept)

        btn_row.addWidget(self.cancel_button)
        btn_row.addWidget(self.select_button)
        root.addLayout(btn_row)

    @property
    def selected_path(self) -> str | None:
        if self.result() != QDialog.DialogCode.Accepted:
            return None
        item = self.candidates_list.currentItem()
        return item.text() if item is not None else None
