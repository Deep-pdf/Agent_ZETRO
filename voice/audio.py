"""Local microphone enumeration and in-memory audio capture (no disk storage)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
DEFAULT_SPEECH_RMS_THRESHOLD = 0.010


class AudioError(Exception):
    """Raised when microphone access or audio recording fails."""


@dataclass(frozen=True)
class MicrophoneInfo:
    """Metadata for an available local microphone input device."""

    index: int
    name: str
    channels: int
    default_samplerate: float


def list_microphones() -> list[MicrophoneInfo]:
    """Return available local input microphones, or empty list if unavailable."""
    try:
        devices = sd.query_devices()
    except Exception:
        return []

    mics: list[MicrophoneInfo] = []
    for idx, dev in enumerate(devices):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in > 0:
            mics.append(
                MicrophoneInfo(
                    index=idx,
                    name=str(dev.get("name", f"Microphone {idx}")),
                    channels=max_in,
                    default_samplerate=float(dev.get("default_samplerate", SAMPLE_RATE)),
                )
            )
    return mics


def resolve_device_info(device_name: str) -> MicrophoneInfo | None:
    """Resolve a configured microphone name (or default) to MicrophoneInfo."""
    mics = list_microphones()
    if not mics:
        return None
    if device_name.strip():
        for mic in mics:
            if mic.name == device_name:
                return mic
    try:
        default_in = sd.default.device[0]
        for mic in mics:
            if mic.index == default_in:
                return mic
    except Exception:
        pass
    return mics[0]


def _resample_to_16k(audio: np.ndarray, orig_rate: int) -> np.ndarray:
    """Resample 1D float32 audio from `orig_rate` to 16000 Hz using numpy."""
    if orig_rate == SAMPLE_RATE or audio.size == 0:
        return audio
    duration = audio.size / float(orig_rate)
    target_len = max(1, int(round(duration * SAMPLE_RATE)))
    old_idx = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(new_idx, old_idx, audio).astype(np.float32)


@dataclass(frozen=True)
class PreprocessedAudio:
    """Preprocessed 16 kHz mono float32 audio with quality telemetry."""

    audio: np.ndarray
    duration_s: float
    peak: float
    rms: float
    clipped: bool
    clipping_ratio: float


class AudioPreprocessor:
    """Lightweight, non-destructive audio preprocessing before Whisper."""

    @staticmethod
    def _gentle_highpass(audio: np.ndarray, alpha: float = 0.96) -> np.ndarray:
        """Remove low-frequency DC/fan rumble without damaging speech frequencies."""
        if audio.size < 2:
            return audio
        out = np.empty_like(audio)
        out[0] = audio[0]
        # Simple 1st-order high-pass filter
        prev_x = audio[0]
        prev_y = audio[0]
        for i in range(1, audio.size):
            cur_x = audio[i]
            cur_y = cur_x - prev_x + alpha * prev_y
            out[i] = cur_y
            prev_x = cur_x
            prev_y = cur_y
        return out

    @classmethod
    def process(
        cls,
        audio: np.ndarray,
        orig_samplerate: int = SAMPLE_RATE,
        noise_suppression: bool = True,
    ) -> PreprocessedAudio:
        """Convert to mono 16kHz, detect clipping, optionally suppress rumble, normalize."""
        if audio.size == 0:
            return PreprocessedAudio(
                audio=np.array([], dtype=np.float32),
                duration_s=0.0,
                peak=0.0,
                rms=0.0,
                clipped=False,
                clipping_ratio=0.0,
            )

        # Ensure 1D mono float32
        mono = audio.mean(axis=1) if audio.ndim > 1 else audio
        mono = mono.astype(np.float32, copy=False)
        mono = _resample_to_16k(mono, orig_samplerate)

        # Clipping detection before normalization
        clipped_samples = int(np.sum(np.abs(mono) >= 0.99))
        clipping_ratio = clipped_samples / float(mono.size)
        clipped = clipping_ratio >= 0.005

        # Remove DC offset
        mono = mono - float(np.mean(mono))

        # Gentle rumble/noise suppression
        if noise_suppression:
            mono = cls._gentle_highpass(mono)

        peak = float(np.max(np.abs(mono)))
        rms = float(np.sqrt(np.mean(np.square(mono))))

        # Normalize only if real signal is present (never amplify pure silence)
        if 0.005 < peak < 0.7:
            mono = (mono * (0.7 / peak)).astype(np.float32)
            peak = 0.7
            rms = float(np.sqrt(np.mean(np.square(mono))))

        return PreprocessedAudio(
            audio=mono,
            duration_s=mono.size / float(SAMPLE_RATE),
            peak=peak,
            rms=rms,
            clipped=clipped,
            clipping_ratio=clipping_ratio,
        )


def test_microphone_quality(
    device_name: str = "",
    duration_s: float = 1.2,
) -> dict[str, object]:
    """Capture a short sample to evaluate microphone noise floor and clipping."""
    recorder = AudioRecorder()
    recorder.start(device_name=device_name)
    time.sleep(max(0.4, duration_s))
    audio = recorder.stop()
    prep = AudioPreprocessor.process(audio, noise_suppression=False)
    recommended = max(0.005, min(0.040, round(prep.rms * 2.8, 3)))
    return {
        "duration_s": round(prep.duration_s, 2),
        "rms": round(prep.rms, 5),
        "peak": round(prep.peak, 4),
        "clipped": prep.clipped,
        "recommended_sensitivity": recommended,
    }


class AudioRecorder:
    """Captures mono float32 audio into memory with adaptive VAD & silence tracking."""

    def __init__(
        self,
        samplerate: int = SAMPLE_RATE,
        speech_threshold: float = DEFAULT_SPEECH_RMS_THRESHOLD,
        level_callback: Callable[[float], None] | None = None,
    ) -> None:
        self._target_samplerate = samplerate
        self._active_samplerate = samplerate
        self._base_threshold = speech_threshold
        self._active_threshold = speech_threshold
        self._level_callback = level_callback
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._recording = False

        self.current_level: float = 0.0
        self._start_time: float = 0.0
        self._last_speech_time: float = 0.0
        self._speech_detected: bool = False
        self._calibration_rms: list[float] = []
        self._calibrated: bool = False
        self._consecutive_loud_chunks: int = 0

    @property
    def is_recording(self) -> bool:
        """Return True while microphone capture is active."""
        return self._recording

    @property
    def has_speech(self) -> bool:
        """Return True if voice activity exceeded the threshold during capture."""
        return self._speech_detected

    def set_speech_threshold(self, threshold: float) -> None:
        """Update base speech RMS sensitivity threshold."""
        self._base_threshold = max(0.002, min(0.050, float(threshold)))
        self._active_threshold = self._base_threshold

    def recording_duration(self) -> float:
        """Return elapsed seconds since recording started."""
        if not self._recording:
            return 0.0
        return max(0.0, time.monotonic() - self._start_time)

    def silence_duration(self) -> float:
        """Return seconds of silence since last detected speech (or start)."""
        if not self._recording:
            return 0.0
        ref = self._last_speech_time if self._speech_detected else self._start_time
        return max(0.0, time.monotonic() - ref)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        if not self._recording:
            return
        chunk = indata[:, 0].copy()
        now = time.monotonic()
        with self._lock:
            self._frames.append(chunk)
            # While waiting for speech, keep a rolling ~2s pre-speech window so memory stays bounded.
            if not self._speech_detected:
                max_pre_samples = self._active_samplerate * 2
                total = sum(f.size for f in self._frames)
                while total > max_pre_samples and len(self._frames) > 1:
                    removed = self._frames.pop(0)
                    total -= removed.size

        if chunk.size > 0:
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            self.current_level = min(1.0, rms * 12.0)

            # Calibrate room noise floor during the first 0.5s before speech detection.
            if not self._calibrated:
                self._calibration_rms.append(rms)
                if now - self._start_time >= 0.5:
                    noise_p90 = float(np.percentile(self._calibration_rms, 90))
                    self._active_threshold = max(
                        self._base_threshold,
                        min(0.04, noise_p90 * 2.5),
                    )
                    self._calibrated = True
                return

            if rms >= self._active_threshold:
                self._consecutive_loud_chunks += 1
                # Require 2+ consecutive loud chunks so single ambient blips don't reset 3s timer
                if self._consecutive_loud_chunks >= 2:
                    self._speech_detected = True
                    self._last_speech_time = now
            else:
                self._consecutive_loud_chunks = 0

            if self._level_callback is not None:
                self._level_callback(self.current_level)

    def start(self, device_name: str = "") -> None:
        """Open the selected microphone stream and begin in-memory capture."""
        if self._recording:
            return

        mic = resolve_device_info(device_name)
        if mic is None:
            raise AudioError(
                "No microphone detected. Connect a microphone and check Windows audio permissions."
            )

        device_idx = mic.index if device_name.strip() else None
        with self._lock:
            self._frames.clear()

        now = time.monotonic()
        self._start_time = now
        self._last_speech_time = now
        self._speech_detected = False
        self._calibration_rms.clear()
        self._calibrated = False
        self._consecutive_loud_chunks = 0
        self._active_threshold = self._base_threshold
        self.current_level = 0.0

        # Try 16kHz first; fall back to device's native sample rate if needed.
        rates_to_try = [self._target_samplerate]
        native_rate = int(mic.default_samplerate)
        if native_rate > 0 and native_rate != self._target_samplerate:
            rates_to_try.append(native_rate)

        last_exc: Exception | None = None
        for rate in rates_to_try:
            try:
                self._stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="float32",
                    device=device_idx,
                    callback=self._audio_callback,
                )
                self._stream.start()
                self._active_samplerate = rate
                self._recording = True
                return
            except Exception as exc:
                last_exc = exc
                self._cleanup_stream()

        raise AudioError(
            f"Could not open microphone ({type(last_exc).__name__ if last_exc else 'Error'})."
        ) from last_exc

    def stop(self) -> np.ndarray:
        """Stop capture, release the microphone, and return 16kHz float32 audio."""
        self._recording = False
        self.current_level = 0.0
        self._cleanup_stream()

        with self._lock:
            if not self._frames:
                return np.array([], dtype=np.float32)
            audio = np.concatenate(self._frames).astype(np.float32)
            self._frames.clear()

        return _resample_to_16k(audio, self._active_samplerate)

    def _cleanup_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
