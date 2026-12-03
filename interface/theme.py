"""Modern dark theme stylesheet for the ZETRO desktop GUI."""

DARK_STYLESHEET = """
QMainWindow, QDialog, QWidget {
    background-color: #12141a;
    color: #e6eaf2;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
}

QFrame#Sidebar {
    background-color: #181b23;
    border-right: 1px solid #262b36;
}

QLabel#BrandTitle {
    font-size: 16pt;
    font-weight: 700;
    color: #ffffff;
    letter-spacing: 1px;
}

QLabel#BrandSubtitle {
    font-size: 8.5pt;
    color: #8f98ab;
}

QLabel#SectionTitle {
    font-size: 9pt;
    font-weight: 600;
    color: #9aa4b8;
    text-transform: uppercase;
    padding-top: 6px;
}

QLabel#StatusBadgeOk {
    background-color: #173326;
    color: #5ee69c;
    border: 1px solid #24573e;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 8.5pt;
}

QLabel#StatusBadgeError {
    background-color: #3a1a20;
    color: #ff7b89;
    border: 1px solid #6b2934;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 8.5pt;
}

QLabel#TypingLabel {
    color: #8f98ab;
    font-style: italic;
    padding: 4px 8px;
}

QComboBox, QLineEdit, QListWidget {
    background-color: #1f232e;
    color: #e6eaf2;
    border: 1px solid #2e3444;
    border-radius: 8px;
    padding: 6px 10px;
}

QComboBox:focus, QLineEdit:focus, QListWidget:focus {
    border: 1px solid #4c8bf5;
}

QListWidget::item {
    padding: 6px;
    border-radius: 4px;
}

QListWidget::item:selected {
    background-color: #2b3448;
    color: #ffffff;
}

QPushButton {
    background-color: #262b38;
    color: #e6eaf2;
    border: 1px solid #353c4d;
    border-radius: 8px;
    padding: 7px 14px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #303748;
}

QPushButton:disabled {
    background-color: #1c1f28;
    color: #677085;
    border-color: #252935;
}

QPushButton#PrimaryButton {
    background-color: #3b76f6;
    color: #ffffff;
    border: 1px solid #4c84ff;
    font-weight: 600;
}

QPushButton#PrimaryButton:hover {
    background-color: #4a83ff;
}

QPushButton#PrimaryButton:disabled {
    background-color: #25365c;
    color: #8ea4d2;
    border-color: #2d4270;
}

QPushButton#DangerButton {
    background-color: #381d23;
    color: #ff8a96;
    border: 1px solid #5e2a35;
}

QPushButton#DangerButton:hover {
    background-color: #4a242c;
}

QScrollArea {
    border: none;
    background-color: #12141a;
}

QFrame#UserBubble {
    background-color: #264887;
    border: 1px solid #3560b0;
    border-radius: 12px;
}

QFrame#AssistantBubble {
    background-color: #1d212b;
    border: 1px solid #2d3342;
    border-radius: 12px;
}

QFrame#SystemBubble {
    background-color: #2c1d22;
    border: 1px solid #59303b;
    border-radius: 12px;
}

QLabel#BubbleHeader {
    font-size: 8.5pt;
    font-weight: 600;
    color: #a9b5cc;
}

QLabel#BubbleBody {
    font-size: 10pt;
    color: #f0f3f9;
}

QScrollBar:vertical {
    background: #14171f;
    width: 10px;
    margin: 0px;
}

QScrollBar::handle:vertical {
    background: #2f3646;
    border-radius: 5px;
    min-height: 24px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
