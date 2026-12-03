"""Background workers for AI requests, discovery, STT, and TTS in ZETRO GUI."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from config.settings import Settings
from core.brain import ZetroBrain
from core.discovery import (
    DiscoverySnapshot,
    discover_ollama,
    run_full_discovery,
    verify_gemini,
    verify_openai,
)
from providers.base_provider import ProviderError
from voice.stt import LocalSTT, STTError
from voice.tts import LocalTTS, TTSError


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


class DiscoveryWorker(QObject):
    """Runs provider connectivity checks and Ollama model discovery off the GUI thread."""

    finished = Signal(object)

    def __init__(
        self,
        settings: Settings,
        mode: str = "all",
        previous_snapshot: DiscoverySnapshot | None = None,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._mode = mode
        self._previous = previous_snapshot

    @Slot()
    def run(self) -> None:
        """Execute discovery/verification and emit a DiscoverySnapshot."""
        if self._mode == "all" or self._previous is None:
            snapshot = run_full_discovery(self._settings)
            self.finished.emit(snapshot)
            return

        gemini = self._previous.gemini
        openai = self._previous.openai
        ollama = self._previous.ollama
        ollama_models = self._previous.ollama_models

        if self._mode == "ollama":
            ollama, ollama_models = discover_ollama(
                self._settings.ollama_base_url,
                self._settings.ollama_model,
            )
        elif self._mode == "gemini":
            gemini = verify_gemini(
                self._settings.gemini_api_key,
                self._settings.gemini_model,
            )
        elif self._mode == "openai":
            openai = verify_openai(
                self._settings.openai_api_key,
                self._settings.openai_model,
            )

        self.finished.emit(
            DiscoverySnapshot(
                gemini=gemini,
                openai=openai,
                ollama=ollama,
                ollama_models=ollama_models,
            )
        )


class TranscriptionWorker(QObject):
    """Runs local Faster-Whisper transcription on a worker thread."""

    finished = Signal(str)
    error = Signal(str)

    def __init__(self, stt: LocalSTT, audio: np.ndarray, language: str = "en") -> None:
        super().__init__()
        self._stt = stt
        self._audio = audio
        self._language = language

    @Slot()
    def run(self) -> None:
        """Transcribe captured audio and emit text or error."""
        try:
            text = self._stt.transcribe(self._audio, language=self._language)
            self.finished.emit(text)
        except STTError as exc:
            self.error.emit(str(exc))
        except Exception as exc:
            self.error.emit(f"Transcription error: {type(exc).__name__}")


class TTSWorker(QObject):
    """Runs local TTS playback on a worker thread."""

    finished = Signal(bool)
    error = Signal(str)

    def __init__(
        self,
        tts: LocalTTS,
        text: str,
        voice_name: str,
        speed: float,
        volume: float,
    ) -> None:
        super().__init__()
        self._tts = tts
        self._text = text
        self._voice_name = voice_name
        self._speed = speed
        self._volume = volume

    @Slot()
    def run(self) -> None:
        """Speak text locally and emit completion status."""
        try:
            spoken = self._tts.speak(
                self._text,
                voice_name=self._voice_name,
                speed=self._speed,
                volume=self._volume,
            )
            self.finished.emit(spoken)
        except TTSError as exc:
            self.error.emit(str(exc))
        except Exception as exc:
            self.error.emit(f"Speech output error: {type(exc).__name__}")
