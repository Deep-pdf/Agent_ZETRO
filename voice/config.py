"""Voice configuration dataclass and defaults for ZETRO."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_STT_MODEL = "base.en"
DEFAULT_STT_LANGUAGE = "en"
DEFAULT_TTS_VOICE = "Microsoft Zira Desktop"


@dataclass
class VoiceSettings:
    """User-configurable local voice and audio settings."""

    voice_enabled: bool = True
    tts_enabled: bool = True
    stt_language: str = DEFAULT_STT_LANGUAGE
    stt_model: str = DEFAULT_STT_MODEL
    tts_voice: str = DEFAULT_TTS_VOICE
    speech_speed: float = 1.0  # 0.6 .. 1.6
    speech_volume: float = 0.9  # 0.0 .. 1.0
    microphone_device: str = ""  # Empty = system default input device
    continuous_listening_enabled: bool = False  # Disabled by default for privacy
