"""Local Text-to-Speech engine using Windows SAPI5 (`pyttsx3`) with female default."""

from __future__ import annotations

import logging
import re
import threading
from typing import Any, Callable


class TTSError(Exception):
    """Raised when local speech synthesis fails."""


def sanitize_for_speech(text: str) -> str:
    """Remove markdown/code blocks and internal metadata before speaking."""
    # Replace fenced code blocks with a brief spoken placeholder
    cleaned = re.sub(r"```[\s\S]*?```", " code block omitted. ", text)
    # Strip inline backticks and markdown formatting characters
    cleaned = re.sub(r"[`*_#>]", "", cleaned)
    # Remove internal status tags if any slipped in
    cleaned = re.sub(r"\[(SYS|FAULT|Route|Provider Error)\][^\n]*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _is_female_voice(name: str, gender: str | None = None) -> bool:
    lowered = name.lower()
    if gender and "female" in str(gender).lower():
        return True
    return any(
        token in lowered
        for token in ("zira", "aria", "jenny", "hazel", "susan", "eva", "female")
    )


class LocalTTS:
    """Thread-safe local TTS wrapper defaulting to a calm female English voice."""

    def __init__(self, engine_factory: Callable[[], Any] | None = None) -> None:
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._stop_requested = False
        self._is_speaking = False
        self._active_engine: Any | None = None
        self._logger = logging.getLogger("zetro.voice.tts")

    @property
    def is_speaking(self) -> bool:
        """Return True while audio output is actively playing."""
        return self._is_speaking

    def _create_engine(self) -> Any:
        if self._engine_factory is not None:
            return self._engine_factory()
        import pyttsx3

        return pyttsx3.init()

    def list_voices(self) -> list[str]:
        """Return available local voice names, prioritizing female English voices."""
        try:
            engine = self._create_engine()
            voices = engine.getProperty("voices") or []
            names = [str(getattr(v, "name", "")) for v in voices if getattr(v, "name", "")]
            female = [n for n in names if _is_female_voice(n)]
            others = [n for n in names if n not in female]
            return female + others
        except Exception:
            return []

    def _select_voice(self, engine: Any, preferred_voice: str) -> None:
        voices = engine.getProperty("voices") or []
        if not voices:
            return
        if preferred_voice:
            for v in voices:
                if preferred_voice.lower() in str(getattr(v, "name", "")).lower():
                    engine.setProperty("voice", v.id)
                    return
        for v in voices:
            if _is_female_voice(
                str(getattr(v, "name", "")),
                getattr(v, "gender", None),
            ):
                engine.setProperty("voice", v.id)
                return

    def speak(
        self,
        text: str,
        voice_name: str = "Microsoft Zira Desktop",
        speed: float = 1.0,
        volume: float = 0.9,
    ) -> bool:
        """Speak sanitized text locally. Returns False if nothing to speak or stopped."""
        spoken_text = sanitize_for_speech(text)
        if not spoken_text:
            return False

        self._stop_requested = False
        with self._lock:
            if self._stop_requested:
                return False
            self._is_speaking = True
            engine = self._create_engine()
            self._active_engine = engine
            try:
                self._select_voice(engine, voice_name)
                clamped_speed = max(0.6, min(1.6, speed))
                clamped_vol = max(0.0, min(1.0, volume))
                engine.setProperty("rate", int(170 * clamped_speed))
                engine.setProperty("volume", clamped_vol)
                engine.say(spoken_text)
                engine.runAndWait()
                return not self._stop_requested
            except Exception as exc:
                raise TTSError(f"Local TTS failed ({type(exc).__name__}).") from exc
            finally:
                self._is_speaking = False
                self._active_engine = None

    def stop(self) -> None:
        """Immediately stop any active speech output."""
        self._stop_requested = True
        engine = self._active_engine
        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
