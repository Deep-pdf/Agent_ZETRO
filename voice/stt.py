"""Local Speech-to-Text engine using Faster-Whisper (no cloud audio uploads)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from voice.audio import SAMPLE_RATE


class STTError(Exception):
    """Raised when local speech transcription fails."""


class LocalSTT:
    """Wraps `faster_whisper.WhisperModel` for local-only English transcription."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str = "default",
        model_instance: Any | None = None,
    ) -> None:
        self._model_size = model_size.strip() or "base.en"
        self._device = device
        self._compute_type = compute_type
        self._model = model_instance
        self._logger = logging.getLogger("zetro.voice.stt")

    @property
    def model_size(self) -> str:
        """Return configured Whisper model identifier."""
        return self._model_size

    def _load_cpu_model(self) -> Any:
        from faster_whisper import WhisperModel

        self._logger.info(
            "Loading local Faster-Whisper model '%s' on CPU (int8)",
            self._model_size,
        )
        return WhisperModel(
            self._model_size,
            device="cpu",
            compute_type="int8",
        )

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._logger.info("Loading local Faster-Whisper model '%s'", self._model_size)
            try:
                self._model = WhisperModel(
                    self._model_size,
                    device=self._device,
                    compute_type=self._compute_type,
                )
            except Exception:
                self._model = self._load_cpu_model()
        return self._model

    @staticmethod
    def has_speech_energy(audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> bool:
        """Return True if audio has enough duration and RMS energy to transcribe."""
        if audio.size < int(samplerate * 0.25):
            return False
        rms = float(np.sqrt(np.mean(np.square(audio))))
        return rms >= 0.001

    def _run_transcribe(self, model: Any, audio: np.ndarray, language: str) -> str:
        segments, _info = model.transcribe(
            audio,
            language=language or "en",
            beam_size=1,
            vad_filter=False,
        )
        return " ".join(
            seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
        ).strip()

    def transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        """Transcribe local 16kHz mono audio to text without cloud calls."""
        if not self.has_speech_energy(audio):
            return ""

        try:
            model = self._ensure_model()
            return self._run_transcribe(model, audio, language)
        except RuntimeError as exc:
            err_lower = str(exc).lower()
            if any(tok in err_lower for tok in ("cublas", "cuda", "cudnn", "dll")):
                self._logger.warning(
                    "CUDA runtime unavailable (%s); falling back to CPU int8.",
                    exc,
                )
                try:
                    self._model = self._load_cpu_model()
                    return self._run_transcribe(self._model, audio, language)
                except Exception as cpu_exc:
                    raise STTError(
                        f"Local transcription failed ({type(cpu_exc).__name__})."
                    ) from cpu_exc
            raise STTError(
                f"Local transcription failed ({type(exc).__name__})."
            ) from exc
        except Exception as exc:
            raise STTError(
                f"Local transcription failed ({type(exc).__name__})."
            ) from exc
