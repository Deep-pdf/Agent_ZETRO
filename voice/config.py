"""Voice configuration dataclass and defaults for ZETRO."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_STT_MODEL = "base.en"
DEFAULT_STT_LANGUAGE = "en"
DEFAULT_TTS_VOICE = "Microsoft Zira Desktop"

PERFORMANCE_BEAM_SIZES: dict[str, int] = {
    "fast": 1,
    "balanced": 3,
    "auto": 3,
    "accuracy": 5,
}


@dataclass
class VoiceSettings:
    """User-configurable local voice, accuracy, and audio settings."""

    voice_enabled: bool = True
    tts_enabled: bool = True
    stt_language: str = DEFAULT_STT_LANGUAGE
    stt_model: str = DEFAULT_STT_MODEL
    performance_mode: str = "balanced"  # auto | fast | balanced | accuracy
    tts_voice: str = DEFAULT_TTS_VOICE
    speech_speed: float = 1.0  # 0.6 .. 1.6
    speech_volume: float = 0.9  # 0.0 .. 1.0
    microphone_device: str = ""  # Empty = system default input device
    input_sensitivity: float = 0.010  # 0.002 .. 0.050 RMS
    noise_suppression_enabled: bool = True
    context_correction_enabled: bool = True
    transcript_preview_enabled: bool = True
    confidence_threshold: float = -0.75  # avg_logprob threshold
    custom_vocabulary: tuple[str, ...] = ()
    continuous_listening_enabled: bool = False  # Disabled by default for privacy
