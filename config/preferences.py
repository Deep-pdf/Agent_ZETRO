"""Persistent user preferences for provider, model, and voice settings.

Stored in a local JSON file (`memory/preferences.json` by default) so user
selections persist across restarts without modifying `.env` or exposing secrets.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path

from config.settings import Settings
from security.permissions import PermissionMode
from voice.config import VoiceSettings

DEFAULT_PREFS_PATH = Path(__file__).resolve().parent.parent / "memory" / "preferences.json"


def load_user_preferences(
    settings: Settings,
    prefs_path: Path = DEFAULT_PREFS_PATH,
) -> Settings:
    """Apply saved provider/model preferences on top of Settings if present."""
    if not prefs_path.is_file():
        return settings
    try:
        data = json.loads(prefs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return settings
    if not isinstance(data, dict):
        return settings

    provider = str(data.get("provider", settings.provider)).strip().lower() or settings.provider
    gemini_model = str(data.get("gemini_model", settings.gemini_model)).strip()
    openai_model = str(data.get("openai_model", settings.openai_model)).strip() or settings.openai_model
    groq_model = str(data.get("groq_model", settings.groq_model)).strip() or settings.groq_model
    ollama_model = str(data.get("ollama_model", settings.ollama_model)).strip() or settings.ollama_model
    free_mode_only = bool(data.get("free_mode_only", settings.free_mode_only))
    raw_disabled = data.get("disabled_providers", list(settings.disabled_providers))
    disabled_providers = (
        tuple(str(p).strip().lower() for p in raw_disabled if str(p).strip())
        if isinstance(raw_disabled, list)
        else settings.disabled_providers
    )

    return replace(
        settings,
        provider=provider,
        gemini_model=gemini_model,
        openai_model=openai_model,
        groq_model=groq_model,
        ollama_model=ollama_model,
        free_mode_only=free_mode_only,
        disabled_providers=disabled_providers,
    )


def save_user_preferences(
    settings: Settings,
    prefs_path: Path = DEFAULT_PREFS_PATH,
) -> None:
    """Persist selected provider and model names without storing API keys."""
    existing: dict = {}
    if prefs_path.is_file():
        try:
            loaded = json.loads(prefs_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    existing.update(
        {
            "provider": settings.provider,
            "gemini_model": settings.gemini_model,
            "openai_model": settings.openai_model,
            "groq_model": settings.groq_model,
            "ollama_model": settings.ollama_model,
            "free_mode_only": bool(settings.free_mode_only),
            "disabled_providers": list(settings.disabled_providers),
        }
    )
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_voice_preferences(prefs_path: Path = DEFAULT_PREFS_PATH) -> VoiceSettings:
    """Load saved VoiceSettings from preferences JSON (continuous listening always starts off)."""
    defaults = VoiceSettings()
    if not prefs_path.is_file():
        return defaults
    try:
        data = json.loads(prefs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return defaults
    raw = data.get("voice") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return defaults

    raw_vocab = raw.get("custom_vocabulary", [])
    vocab = tuple(str(v).strip() for v in raw_vocab if str(v).strip()) if isinstance(raw_vocab, list) else ()

    return VoiceSettings(
        voice_enabled=bool(raw.get("voice_enabled", defaults.voice_enabled)),
        tts_enabled=bool(raw.get("tts_enabled", defaults.tts_enabled)),
        stt_language=str(raw.get("stt_language", defaults.stt_language)),
        stt_model=str(raw.get("stt_model", defaults.stt_model)),
        performance_mode=str(raw.get("performance_mode", defaults.performance_mode)),
        tts_voice=str(raw.get("tts_voice", defaults.tts_voice)),
        speech_speed=float(raw.get("speech_speed", defaults.speech_speed)),
        speech_volume=float(raw.get("speech_volume", defaults.speech_volume)),
        microphone_device=str(raw.get("microphone_device", defaults.microphone_device)),
        input_sensitivity=float(raw.get("input_sensitivity", defaults.input_sensitivity)),
        noise_suppression_enabled=bool(
            raw.get("noise_suppression_enabled", defaults.noise_suppression_enabled)
        ),
        context_correction_enabled=bool(
            raw.get("context_correction_enabled", defaults.context_correction_enabled)
        ),
        transcript_preview_enabled=bool(
            raw.get("transcript_preview_enabled", defaults.transcript_preview_enabled)
        ),
        confidence_threshold=float(
            raw.get("confidence_threshold", defaults.confidence_threshold)
        ),
        custom_vocabulary=vocab,
        # Privacy: continuous listening never auto-starts silently on launch.
        continuous_listening_enabled=False,
    )


def save_voice_preferences(
    voice_settings: VoiceSettings,
    prefs_path: Path = DEFAULT_PREFS_PATH,
) -> None:
    """Persist VoiceSettings to preferences JSON (never stores audio)."""
    existing: dict = {}
    if prefs_path.is_file():
        try:
            loaded = json.loads(prefs_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    voice_dict = asdict(voice_settings)
    voice_dict["continuous_listening_enabled"] = False
    existing["voice"] = voice_dict
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def load_permission_preferences(
    default_dirs: tuple[Path, ...],
    prefs_path: Path = DEFAULT_PREFS_PATH,
) -> tuple[str, tuple[Path, ...]]:
    """Load saved permission mode and approved directories from preferences JSON."""
    if not prefs_path.is_file():
        return PermissionMode.PARTIAL_PERMISSION, default_dirs
    try:
        data = json.loads(prefs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return PermissionMode.PARTIAL_PERMISSION, default_dirs

    raw = data.get("permissions") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return PermissionMode.PARTIAL_PERMISSION, default_dirs

    mode = str(raw.get("mode", PermissionMode.PARTIAL_PERMISSION))
    if mode not in PermissionMode.ALL_MODES:
        mode = PermissionMode.PARTIAL_PERMISSION

    raw_dirs = raw.get("allowed_dirs")
    if isinstance(raw_dirs, list) and raw_dirs:
        dirs = tuple(Path(str(d)).expanduser().resolve() for d in raw_dirs if str(d).strip())
        if dirs:
            return mode, dirs

    return mode, default_dirs


def save_permission_preferences(
    mode: str,
    allowed_dirs: tuple[Path, ...],
    prefs_path: Path = DEFAULT_PREFS_PATH,
) -> None:
    """Persist permission mode and approved directories (never stores secrets)."""
    existing: dict = {}
    if prefs_path.is_file():
        try:
            loaded = json.loads(prefs_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}

    existing["permissions"] = {
        "mode": mode,
        "allowed_dirs": [str(d) for d in allowed_dirs],
    }
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
