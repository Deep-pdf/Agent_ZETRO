"""Reusable PySide6 widgets for the ZETRO desktop GUI."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from memory.manager import MemoryManager


class MessageBubble(QFrame):
    """Styled chat bubble for user, assistant, or system messages."""

    def __init__(self, sender_label: str, text: str, role: str) -> None:
        super().__init__()
        if role == "user":
            self.setObjectName("UserBubble")
        elif role == "assistant":
            self.setObjectName("AssistantBubble")
        else:
            self.setObjectName("SystemBubble")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 10)
        layout.setSpacing(4)

        header = QLabel(sender_label)
        header.setObjectName("BubbleHeader")
        layout.addWidget(header)

        body = QLabel(text)
        body.setObjectName("BubbleBody")
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(body)

        self.setMaximumWidth(640)


class ChatPanel(QWidget):
    """Main chat area with header, scrollable bubbles, typing indicator, and input."""

    send_requested = Signal(str)
    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header bar
        header_row = QHBoxLayout()
        self.header_title = QLabel("ZETRO Chat")
        self.header_title.setStyleSheet("font-size: 12pt; font-weight: 600;")
        header_row.addWidget(self.header_title)
        header_row.addStretch()

        self.clear_button = QPushButton("Clear Chat")
        self.clear_button.clicked.connect(self.clear_requested.emit)
        header_row.addWidget(self.clear_button)
        root.addLayout(header_row)

        # Scrollable messages area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.messages_container = QWidget()
        self.messages_layout = QVBoxLayout(self.messages_container)
        self.messages_layout.setContentsMargins(4, 4, 4, 4)
        self.messages_layout.setSpacing(10)
        self.messages_layout.addStretch()
        self.scroll_area.setWidget(self.messages_container)
        root.addWidget(self.scroll_area, stretch=1)

        # Typing indicator
        self.typing_label = QLabel("")
        self.typing_label.setObjectName("TypingLabel")
        self.typing_label.setVisible(False)
        root.addWidget(self.typing_label)

        # Input row
        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Type a message and press Enter...")
        self.input_field.returnPressed.connect(self._on_send_clicked)
        input_row.addWidget(self.input_field, stretch=1)

        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("PrimaryButton")
        self.send_button.clicked.connect(self._on_send_clicked)
        input_row.addWidget(self.send_button)
        root.addLayout(input_row)

    def _on_send_clicked(self) -> None:
        text = self.input_field.text().strip()
        if not text:
            return
        self.input_field.clear()
        self.send_requested.emit(text)

    def add_message(self, sender_label: str, text: str, role: str) -> None:
        """Append a styled message bubble and scroll to the bottom."""
        bubble = MessageBubble(sender_label=sender_label, text=text, role=role)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        if role == "user":
            row.addStretch()
            row.addWidget(bubble)
        else:
            row.addWidget(bubble)
            row.addStretch()

        insert_index = max(0, self.messages_layout.count() - 1)
        self.messages_layout.insertLayout(insert_index, row)
        QTimer.singleShot(20, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        bar = self.scroll_area.verticalScrollBar()
        bar.setValue(bar.maximum())

    def clear_messages(self) -> None:
        """Remove all message bubbles from the chat view."""
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            if item is not None and item.layout() is not None:
                sub_layout = item.layout()
                while sub_layout.count():
                    child = sub_layout.takeAt(0)
                    if child is not None and child.widget() is not None:
                        child.widget().deleteLater()

    def set_busy(self, busy: bool, provider_label: str = "") -> None:
        """Toggle loading/typing indicator and input lock while AI responds."""
        self.input_field.setEnabled(not busy)
        self.send_button.setEnabled(not busy)
        if busy:
            target = f" ({provider_label})" if provider_label else ""
            self.typing_label.setText(f"ZETRO{target} is thinking...")
            self.typing_label.setVisible(True)
        else:
            self.typing_label.setVisible(False)
            self.input_field.setFocus()


class MemoryPanel(QWidget):
    """Sidebar panel for viewing, adding, and deleting saved memories."""

    status_message = Signal(str, bool)

    def __init__(self, memory_manager: MemoryManager | None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._memory = memory_manager
        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        title = QLabel("Saved Memories")
        title.setObjectName("SectionTitle")
        layout.addWidget(title)

        self.memory_list = QListWidget()
        self.memory_list.setAlternatingRowColors(False)
        layout.addWidget(self.memory_list, stretch=1)

        add_row = QHBoxLayout()
        add_row.setSpacing(6)
        self.add_input = QLineEdit()
        self.add_input.setPlaceholderText("Add a fact or preference...")
        self.add_input.returnPressed.connect(self._on_add_memory)
        add_row.addWidget(self.add_input, stretch=1)

        self.add_button = QPushButton("Add")
        self.add_button.clicked.connect(self._on_add_memory)
        add_row.addWidget(self.add_button)
        layout.addLayout(add_row)

        self.delete_button = QPushButton("Delete Selected")
        self.delete_button.setObjectName("DangerButton")
        self.delete_button.clicked.connect(self._on_delete_memory)
        layout.addWidget(self.delete_button)

        if self._memory is None:
            self.add_input.setEnabled(False)
            self.add_button.setEnabled(False)
            self.delete_button.setEnabled(False)

    def refresh(self) -> None:
        """Reload memories from MemoryManager into the list widget."""
        self.memory_list.clear()
        if self._memory is None:
            return
        for mem in self._memory.list_memories(limit=100):
            item = QListWidgetItem(f"[{mem.id}] {mem.content}")
            item.setData(Qt.ItemDataRole.UserRole, mem.id)
            item.setToolTip(f"Category: {mem.category} | Updated: {mem.updated_at}")
            self.memory_list.addItem(item)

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
                f"Saved memory #{record.id}."
                if created
                else f"Memory #{record.id} already exists (updated)."
            )
            self.status_message.emit(msg, False)
        except ValueError as exc:
            QMessageBox.warning(self, "Memory Refused", str(exc))
            self.status_message.emit(str(exc), True)

    def _on_delete_memory(self) -> None:
        if self._memory is None:
            return
        selected = self.memory_list.currentItem()
        if selected is None:
            QMessageBox.information(self, "Delete Memory", "Select a memory to delete.")
            return

        mem_id = int(selected.data(Qt.ItemDataRole.UserRole))
        confirm = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Delete this saved memory?\n\n{selected.text()}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            if self._memory.delete_memory(mem_id):
                self.refresh()
                self.status_message.emit(f"Deleted memory #{mem_id}.", False)
