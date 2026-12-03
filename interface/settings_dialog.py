"""Settings dialog for the ZETRO desktop GUI."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from config.settings import Settings


class SettingsDialog(QDialog):
    """Modal dialog for configuring active provider and model names.

    Never displays or edits raw API keys; only shows whether keys are
    configured in the environment.
    """

    def __init__(self, settings: Settings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings
        self.setWindowTitle("ZETRO Settings")
        self.setMinimumWidth(420)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.provider_combo = QComboBox()
        self.provider_combo.addItems(["gemini", "openai", "ollama"])
        current_mode = self._settings.provider.lower()
        alias_map = {"cloud": "openai", "local": "ollama"}
        current_mode = alias_map.get(current_mode, current_mode)
        idx = self.provider_combo.findText(current_mode)
        if idx >= 0:
            self.provider_combo.setCurrentIndex(idx)
        form.addRow("Default Provider:", self.provider_combo)

        self.gemini_model_input = QLineEdit(self._settings.gemini_model)
        self.gemini_model_input.setPlaceholderText("e.g. gemini-2.5-flash")
        form.addRow("Gemini Model:", self.gemini_model_input)

        self.openai_model_input = QLineEdit(self._settings.openai_model)
        self.openai_model_input.setPlaceholderText("e.g. gpt-4o-mini")
        form.addRow("OpenAI Model:", self.openai_model_input)

        self.ollama_model_input = QLineEdit(self._settings.ollama_model)
        self.ollama_model_input.setPlaceholderText("e.g. llama3.2")
        form.addRow("Ollama Model:", self.ollama_model_input)

        gemini_key_status = "Configured (.env)" if self._settings.has_gemini_key else "Not configured"
        openai_key_status = "Configured (.env)" if self._settings.has_openai_key else "Not configured"
        form.addRow("Gemini API Key:", QLabel(gemini_key_status))
        form.addRow("OpenAI API Key:", QLabel(openai_key_status))

        root.addLayout(form)

        note = QLabel(
            "API keys are read from .env only and are never displayed or logged here."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #8f98ab; font-size: 8.5pt;")
        root.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def updated_settings(self) -> Settings:
        """Return a new Settings instance with the edited provider and models."""
        return replace(
            self._settings,
            provider=self.provider_combo.currentText().strip().lower(),
            gemini_model=self.gemini_model_input.text().strip(),
            openai_model=self.openai_model_input.text().strip() or self._settings.openai_model,
            ollama_model=self.ollama_model_input.text().strip() or self._settings.ollama_model,
        )
