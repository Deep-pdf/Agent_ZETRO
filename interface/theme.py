"""Fallout-inspired Pip-Boy & RobCo CRT theme configuration and stylesheet."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    """Color palette for a CRT terminal theme."""

    bg: str
    panel: str
    secondary_panel: str
    primary: str
    highlight: str
    muted: str
    warning: str
    error: str


PALETTES: dict[str, Palette] = {
    "phosphor_green": Palette(
        bg="#080D08",
        panel="#101A10",
        secondary_panel="#172317",
        primary="#8CFF65",
        highlight="#B5FF91",
        muted="#527D49",
        warning="#FFB347",
        error="#FF5757",
    ),
    "amber_crt": Palette(
        bg="#0E0904",
        panel="#1A1208",
        secondary_panel="#24190B",
        primary="#FFB347",
        highlight="#FFD28A",
        muted="#8A5E24",
        warning="#FFE066",
        error="#FF5757",
    ),
    "vault_blue": Palette(
        bg="#060B10",
        panel="#0D1722",
        secondary_panel="#132130",
        primary="#7AD7FF",
        highlight="#B5EAFF",
        muted="#3E6E85",
        warning="#FFB347",
        error="#FF5757",
    ),
}


@dataclass
class ThemeConfig:
    """Configurable visual and CRT effect settings for the ZETRO GUI."""

    preset: str = "phosphor_green"
    brightness: int = 100  # 60..120
    crt_effects_enabled: bool = True
    scanline_intensity: int = 24  # 0..80
    flicker_enabled: bool = False
    typing_animation_enabled: bool = True
    sound_effects_enabled: bool = False

    def get_palette(self) -> Palette:
        """Return the Palette for the configured preset."""
        return PALETTES.get(self.preset, PALETTES["phosphor_green"])


def _scale_hex(hex_color: str, factor: float) -> str:
    """Scale an `#RRGGBB` color by `factor` for brightness adjustment."""
    cleaned = hex_color.lstrip("#")
    r = max(0, min(255, int(int(cleaned[0:2], 16) * factor)))
    g = max(0, min(255, int(int(cleaned[2:4], 16) * factor)))
    b = max(0, min(255, int(int(cleaned[4:6], 16) * factor)))
    return f"#{r:02X}{g:02X}{b:02X}"


def build_stylesheet(config: ThemeConfig) -> str:
    """Generate a sharp, industrial RobCo/Pip-Boy QSS stylesheet."""
    p = config.get_palette()
    factor = max(0.6, min(1.2, config.brightness / 100.0))
    primary = _scale_hex(p.primary, factor)
    highlight = _scale_hex(p.highlight, factor)
    muted = _scale_hex(p.muted, factor)

    return f"""
QMainWindow, QDialog, QWidget {{
    background-color: {p.bg};
    color: {primary};
    font-family: "Consolas", "Courier New", monospace;
    font-size: 10pt;
}}

QFrame#ChassisHeader, QFrame#ChassisFooter {{
    background-color: {p.panel};
    border: 1px solid {muted};
    border-radius: 0px;
}}

QFrame#PipPanel {{
    background-color: {p.panel};
    border: 1px solid {muted};
    border-radius: 0px;
}}

QFrame#PipSubPanel {{
    background-color: {p.secondary_panel};
    border: 1px solid {muted};
    border-radius: 0px;
}}

QFrame#TerminalBox {{
    background-color: {p.bg};
    border: 2px solid {muted};
    border-radius: 0px;
}}

QLabel#HeaderTitle {{
    color: {highlight};
    font-size: 13pt;
    font-weight: 700;
    letter-spacing: 2px;
}}

QLabel#HeaderSubtitle {{
    color: {muted};
    font-size: 8.5pt;
    letter-spacing: 1px;
}}

QLabel#SectionBracket {{
    color: {highlight};
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 1px;
    border-bottom: 1px solid {muted};
    padding-bottom: 4px;
}}

QLabel#StatusOk {{
    color: {highlight};
    font-weight: 700;
}}

QLabel#StatusWarn {{
    color: {p.warning};
    font-weight: 700;
}}

QLabel#StatusErr {{
    color: {p.error};
    font-weight: 700;
}}

QLabel#PromptLabel {{
    color: {highlight};
    font-weight: 700;
}}

QPushButton#NavTab {{
    background-color: {p.panel};
    color: {primary};
    border: 1px solid {muted};
    border-radius: 0px;
    padding: 7px 14px;
    font-weight: 700;
    letter-spacing: 1px;
}}

QPushButton#NavTab:hover {{
    background-color: {p.secondary_panel};
    border-color: {primary};
}}

QPushButton#NavTab[active="true"] {{
    background-color: {primary};
    color: {p.bg};
    border: 1px solid {highlight};
}}

QPushButton {{
    background-color: {p.secondary_panel};
    color: {primary};
    border: 1px solid {muted};
    border-radius: 0px;
    padding: 6px 12px;
    font-weight: 700;
}}

QPushButton:hover {{
    background-color: {primary};
    color: {p.bg};
    border-color: {highlight};
}}

QPushButton:disabled {{
    background-color: {p.panel};
    color: {muted};
    border-color: {muted};
}}

QPushButton#DangerButton {{
    color: {p.error};
    border-color: {p.error};
}}

QPushButton#DangerButton:hover {{
    background-color: {p.error};
    color: {p.bg};
}}

QLineEdit, QPlainTextEdit, QTextEdit, QComboBox, QListWidget {{
    background-color: {p.bg};
    color: {primary};
    border: 1px solid {muted};
    border-radius: 0px;
    padding: 6px;
    selection-background-color: {primary};
    selection-color: {p.bg};
}}

QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QListWidget:focus {{
    border: 1px solid {primary};
}}

QListWidget::item {{
    padding: 6px 8px;
    border-bottom: 1px solid {p.secondary_panel};
}}

QListWidget::item:selected {{
    background-color: {primary};
    color: {p.bg};
    font-weight: 700;
}}

QCheckBox {{
    spacing: 8px;
    color: {primary};
}}

QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {primary};
    background-color: {p.bg};
}}

QCheckBox::indicator:checked {{
    background-color: {primary};
}}

QSlider::groove:horizontal {{
    border: 1px solid {muted};
    height: 6px;
    background: {p.bg};
}}

QSlider::handle:horizontal {{
    background: {primary};
    border: 1px solid {highlight};
    width: 12px;
    margin: -4px 0;
}}

QScrollBar:vertical {{
    background: {p.bg};
    width: 10px;
    border-left: 1px solid {muted};
}}

QScrollBar::handle:vertical {{
    background: {muted};
    min-height: 20px;
}}

QScrollBar::handle:vertical:hover {{
    background: {primary};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QProgressBar {{
    background-color: {p.bg};
    color: {highlight};
    border: 1px solid {muted};
    border-radius: 0px;
    text-align: center;
    height: 16px;
}}

QProgressBar::chunk {{
    background-color: {primary};
}}
"""
