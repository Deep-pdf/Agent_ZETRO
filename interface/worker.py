"""Background worker for non-blocking AI requests in the ZETRO GUI."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from core.brain import ZetroBrain
from providers.base_provider import ProviderError


class ChatWorker(QObject):
    """Executes `ZetroBrain.ask()` on a worker thread without blocking the GUI."""

    finished = Signal(object)
    error = Signal(str)

    def __init__(self, brain: ZetroBrain, message: str) -> None:
        super().__init__()
        self._brain = brain
        self._message = message

    @Slot()
    def run(self) -> None:
        """Run the AI request and emit either `finished` or `error`."""
        try:
            response = self._brain.ask(self._message)
            self.finished.emit(response)
        except ProviderError as exc:
            self.error.emit(str(exc))
        except Exception as exc:
            self.error.emit(f"Unexpected error: {type(exc).__name__}")
