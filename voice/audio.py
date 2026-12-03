"""Local microphone enumeration and in-memory audio capture (no disk storage)."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000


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


def resolve_device_index(device_name: str) -> int | None:
    """Resolve a configured microphone name to its sounddevice index."""
    if not device_name.strip():
        return None
    for mic in list_microphones():
        if mic.name == device_name:
            return mic.index
    return None


class AudioRecorder:
    """Captures 16kHz mono float32 audio into memory without saving files."""

    def __init__(
        self,
        samplerate: int = SAMPLE_RATE,
        level_callback: Callable[[float], None] | None = None,
    ) -> None:
        self._samplerate = samplerate
        self._level_callback = level_callback
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._recording = False

    @property
    def is_recording(self) -> bool:
        """Return True while microphone capture is active."""
        return self._recording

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
        with self._lock:
            self._frames.append(chunk)
        if self._level_callback is not None and chunk.size > 0:
            rms = float(np.sqrt(np.mean(np.square(chunk))))
            self._level_callback(min(1.0, rms * 8.0))

    def start(self, device_name: str = "") -> None:
        """Open the selected microphone stream and begin in-memory capture."""
        if self._recording:
            return

        mics = list_microphones()
        if not mics:
            raise AudioError(
                "No microphone detected. Connect a microphone and check Windows audio permissions."
            )

        device_idx = resolve_device_index(device_name)
        with self._lock:
            self._frames.clear()

        try:
            self._stream = sd.InputStream(
                samplerate=self._samplerate,
                channels=1,
                dtype="float32",
                device=device_idx,
                callback=self._audio_callback,
            )
            self._stream.start()
            self._recording = True
        except Exception as exc:
            self._cleanup_stream()
            raise AudioError(
                f"Could not open microphone ({type(exc).__name__})."
            ) from exc

    def stop(self) -> np.ndarray:
        """Stop capture, release the microphone, and return 1D float32 audio."""
        self._recording = False
        self._cleanup_stream()

        with self._lock:
            if not self._frames:
                return np.array([], dtype=np.float32)
            audio = np.concatenate(self._frames).astype(np.float32)
            self._frames.clear()
        return audio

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
