"""Local Speech-to-Text engine using Faster-Whisper (no cloud audio uploads)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import logging
import sys
import time
from typing import Any, Sequence

import ctranslate2
import numpy as np

from voice.audio import AudioPreprocessor, SAMPLE_RATE
from voice.config import PERFORMANCE_BEAM_SIZES
from voice.context import TranscriptionContextManager
from voice.corrector import TranscriptionCorrector


class STTError(Exception):
    """Raised when local speech transcription fails."""


@dataclass(frozen=True)
class ComputeBackend:
    """Detected compute backend for Faster-Whisper inference."""

    device: str  # "cuda" or "cpu"
    compute_type: str  # "int8_float16" or "int8"
    label: str  # Human-readable status


@dataclass(frozen=True)
class TranscriptionResult:
    """Full output from the shared local transcription & correction pipeline."""

    raw_text: str
    text: str
    confidence: float
    is_uncertain: bool
    uncertain_segments: tuple[str, ...]
    audio_duration_s: float
    latency_s: float
    real_time_factor: float
    device_used: str
    model_size: str
    clipped: bool
    correction_applied: bool


def detect_compute_backend() -> ComputeBackend:
    """Detect whether CUDA int8_float16 is genuinely usable at startup.

    Never assumes CUDA works solely because an NVIDIA GPU is present; verifies
    that `ctranslate2` sees a CUDA device AND `cublas64_12.dll` is loadable on
    Windows before choosing CUDA.
    """
    try:
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0

    if cuda_count > 0:
        if sys.platform == "win32":
            try:
                ctypes.WinDLL("cublas64_12.dll")
                return ComputeBackend(
                    device="cuda",
                    compute_type="int8_float16",
                    label="GPU CUDA (int8_float16)",
                )
            except OSError:
                pass
        else:
            return ComputeBackend(
                device="cuda",
                compute_type="int8_float16",
                label="GPU CUDA (int8_float16)",
            )

    return ComputeBackend(
        device="cpu",
        compute_type="int8",
        label="CPU (int8)",
    )


class LocalSTT:
    """Shared local speech-to-text pipeline powered by Faster-Whisper."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str = "default",
        model_instance: Any | None = None,
    ) -> None:
        self._model_size = model_size.strip() or "base.en"
        self._requested_device = device
        self._requested_compute = compute_type
        self._model = model_instance
        self._backend = (
            detect_compute_backend()
            if device == "auto"
            else ComputeBackend(device=device, compute_type=compute_type, label=f"{device} ({compute_type})")
        )
        self._logger = logging.getLogger("zetro.voice.stt")

    @property
    def model_size(self) -> str:
        """Return configured Whisper model identifier."""
        return self._model_size

    @property
    def backend_label(self) -> str:
        """Return active CPU/GPU inference backend label."""
        return self._backend.label

    def _load_cpu_model(self) -> Any:
        from faster_whisper import WhisperModel

        self._backend = ComputeBackend(device="cpu", compute_type="int8", label="CPU (int8)")
        self._logger.info("Loading local Faster-Whisper model '%s' on CPU (int8)", self._model_size)
        return WhisperModel(self._model_size, device="cpu", compute_type="int8")

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._logger.info(
                "Loading Faster-Whisper '%s' on %s",
                self._model_size,
                self._backend.label,
            )
            try:
                self._model = WhisperModel(
                    self._model_size,
                    device=self._backend.device,
                    compute_type=self._backend.compute_type,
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

    def _run_transcribe(
        self,
        model: Any,
        audio: np.ndarray,
        language: str,
        beam_size: int,
        initial_prompt: str | None,
        hotwords: str | None,
        use_vad: bool,
    ) -> tuple[str, float, tuple[str, ...]]:
        kwargs: dict[str, Any] = {
            "language": language or "en",
            "beam_size": beam_size,
            "without_timestamps": True,
            "word_timestamps": False,
            "condition_on_previous_text": False,
            "vad_filter": use_vad,
        }
        if use_vad:
            kwargs["vad_parameters"] = {
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 200,
            }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        if hotwords:
            kwargs["hotwords"] = hotwords

        segments, _info = model.transcribe(audio, **kwargs)
        texts: list[str] = []
        logprobs: list[float] = []
        uncertain: list[str] = []

        for seg in segments:
            seg_text = getattr(seg, "text", "").strip()
            if not seg_text:
                continue
            texts.append(seg_text)
            lp = getattr(seg, "avg_logprob", None)
            if isinstance(lp, (int, float)):
                logprobs.append(float(lp))
                if float(lp) < -0.75:
                    uncertain.append(seg_text)

        avg_conf = sum(logprobs) / len(logprobs) if logprobs else 0.0
        return " ".join(texts).strip(), avg_conf, tuple(uncertain)

    def transcribe_with_pipeline(
        self,
        audio: np.ndarray,
        language: str = "en",
        performance_mode: str = "balanced",
        noise_suppression: bool = True,
        context_correction: bool = True,
        confidence_threshold: float = -0.75,
        custom_vocabulary: Sequence[str] = (),
        recent_turns: Sequence[str] = (),
        use_vad: bool = True,
    ) -> TranscriptionResult:
        """Execute full local pipeline: preprocess -> VAD/Whisper -> context -> correction."""
        prep = AudioPreprocessor.process(
            audio,
            orig_samplerate=SAMPLE_RATE,
            noise_suppression=noise_suppression,
        )
        if not self.has_speech_energy(prep.audio):
            return TranscriptionResult(
                raw_text="",
                text="",
                confidence=0.0,
                is_uncertain=False,
                uncertain_segments=(),
                audio_duration_s=prep.duration_s,
                latency_s=0.0,
                real_time_factor=0.0,
                device_used=self._backend.label,
                model_size=self._model_size,
                clipped=prep.clipped,
                correction_applied=False,
            )

        beam_size = PERFORMANCE_BEAM_SIZES.get(performance_mode.lower(), 3)
        ctx = TranscriptionContextManager(custom_vocabulary=custom_vocabulary)
        initial_prompt = ctx.build_initial_prompt(recent_turns=recent_turns)
        hotwords = ctx.build_hotwords()

        t0 = time.perf_counter()
        try:
            model = self._ensure_model()
            raw_text, avg_conf, uncertain_segs = self._run_transcribe(
                model,
                prep.audio,
                language,
                beam_size,
                initial_prompt,
                hotwords,
                use_vad,
            )
        except RuntimeError as exc:
            err_lower = str(exc).lower()
            if any(tok in err_lower for tok in ("cublas", "cuda", "cudnn", "dll")):
                self._logger.warning(
                    "CUDA runtime unavailable (%s); falling back to CPU int8.",
                    exc,
                )
                try:
                    self._model = self._load_cpu_model()
                    raw_text, avg_conf, uncertain_segs = self._run_transcribe(
                        self._model,
                        prep.audio,
                        language,
                        beam_size,
                        initial_prompt,
                        hotwords,
                        use_vad,
                    )
                except Exception as cpu_exc:
                    raise STTError(
                        f"Local transcription failed ({type(cpu_exc).__name__})."
                    ) from cpu_exc
            else:
                raise STTError(
                    f"Local transcription failed ({type(exc).__name__})."
                ) from exc
        except Exception as exc:
            raise STTError(
                f"Local transcription failed ({type(exc).__name__})."
            ) from exc

        latency_s = max(0.001, time.perf_counter() - t0)
        rtf = latency_s / prep.duration_s if prep.duration_s > 0 else 0.0

        if context_correction and raw_text:
            corr = TranscriptionCorrector(custom_vocabulary=custom_vocabulary).correct(
                raw_text,
                confidence=avg_conf,
            )
            final_text = corr.corrected_text
            correction_applied = corr.changed
        else:
            final_text = raw_text
            correction_applied = False

        is_uncertain = bool(raw_text) and (
            avg_conf < confidence_threshold or len(uncertain_segs) > 0
        )

        return TranscriptionResult(
            raw_text=raw_text,
            text=final_text,
            confidence=avg_conf,
            is_uncertain=is_uncertain,
            uncertain_segments=uncertain_segs,
            audio_duration_s=prep.duration_s,
            latency_s=latency_s,
            real_time_factor=rtf,
            device_used=self._backend.label,
            model_size=self._model_size,
            clipped=prep.clipped,
            correction_applied=correction_applied,
        )

    def transcribe(self, audio: np.ndarray, language: str = "en") -> str:
        """Backward-compatible helper returning only the transcribed text."""
        result = self.transcribe_with_pipeline(audio, language=language, use_vad=False)
        return result.text
