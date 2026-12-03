"""Lightweight CRT scanline, vignette, and subtle flicker overlay."""

from __future__ import annotations

import random

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QWidget

from interface.theme import ThemeConfig


class CRTOverlay(QWidget):
    """Non-interactive CRT scanlines and subtle flicker overlay."""

    def __init__(self, config: ThemeConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._flicker_alpha = 0

        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._flicker_timer = QTimer(self)
        self._flicker_timer.setInterval(140)
        self._flicker_timer.timeout.connect(self._on_flicker_tick)
        self.apply_config(config)

    def apply_config(self, config: ThemeConfig) -> None:
        """Update scanline/flicker state from ThemeConfig."""
        self._config = config
        if not config.crt_effects_enabled:
            self._flicker_timer.stop()
            self.setVisible(False)
            return

        self.setVisible(True)
        if config.flicker_enabled:
            if not self._flicker_timer.isActive():
                self._flicker_timer.start()
        else:
            self._flicker_timer.stop()
            self._flicker_alpha = 0
        self.update()

    def _on_flicker_tick(self) -> None:
        self._flicker_alpha = random.choice((0, 0, 0, 3, 6))
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw horizontal CRT scanlines and subtle screen flicker."""
        if not self._config.crt_effects_enabled:
            return

        painter = QPainter(self)
        width = self.width()
        height = self.height()

        # Scanlines
        alpha = max(0, min(90, int(self._config.scanline_intensity)))
        if alpha > 0:
            line_color = QColor(0, 0, 0, alpha)
            painter.setPen(line_color)
            for y in range(0, height, 3):
                painter.drawLine(0, y, width, y)

        # Subtle CRT flicker wash
        if self._config.flicker_enabled and self._flicker_alpha > 0:
            p = self._config.get_palette()
            wash = QColor(p.primary)
            wash.setAlpha(self._flicker_alpha)
            painter.fillRect(0, 0, width, height, wash)

        painter.end()
