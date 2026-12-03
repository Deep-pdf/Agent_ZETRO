"""Persistent user preferences for provider and model selection.

Stored in a local JSON file (`memory/preferences.json` by default) so user
selections persist across restarts without modifying `.env` or exposing secrets.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from config.settings import Settings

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
    ollama_model = str(data.get("ollama_model", settings.ollama_model)).strip() or settings.ollama_model

    return replace(
        settings,
        provider=provider,
        gemini_model=gemini_model,
        openai_model=openai_model,
        ollama_model=ollama_model,
    )


def save_user_preferences(
    settings: Settings,
    prefs_path: Path = DEFAULT_PREFS_PATH,
) -> None:
    """Persist selected provider and model names without storing API keys."""
    payload = {
        "provider": settings.provider,
        "gemini_model": settings.gemini_model,
        "openai_model": settings.openai_model,
        "ollama_model": settings.ollama_model,
    }
    prefs_path.parent.mkdir(parents=True, exist_ok=True)
    prefs_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
