"""AI provider router for ZETRO.

Selects between configured AI providers ('gemini', 'openai', 'ollama') based
on explicit configuration or user selection. Legacy aliases ('cloud' -> 'openai',
'local' -> 'ollama') are also accepted for backward compatibility.
"""

from __future__ import annotations

from config.settings import Settings
from providers.base_provider import BaseProvider, ProviderError
from providers.gemini_provider import GeminiProvider
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider

PROVIDER_ALIASES: dict[str, str] = {
    "cloud": "openai",
    "local": "ollama",
}


class AIRouter:
    """Routes requests to the currently selected AI provider."""

    def __init__(
        self,
        settings: Settings,
        providers: dict[str, BaseProvider] | None = None,
    ) -> None:
        self._settings = settings
        self._providers: dict[str, BaseProvider] = (
            dict(providers)
            if providers is not None
            else {
                "gemini": GeminiProvider(
                    api_key=settings.gemini_api_key,
                    model=settings.gemini_model,
                ),
                "openai": OpenAIProvider(
                    api_key=settings.openai_api_key,
                    model=settings.openai_model,
                ),
                "ollama": OllamaProvider(
                    base_url=settings.ollama_base_url,
                    model=settings.ollama_model,
                ),
            }
        )
        self._active_mode = self._validate_mode(settings.provider)

    def _validate_mode(self, mode: str) -> str:
        """Validate and normalize provider name (including legacy aliases)."""
        normalized = mode.strip().lower()
        canonical = PROVIDER_ALIASES.get(normalized, normalized)
        if canonical not in self._providers:
            supported = ", ".join(sorted(self._providers.keys()))
            raise ProviderError(
                f"Invalid provider '{mode}'. Supported providers: {supported}."
            )
        return canonical

    @property
    def active_mode(self) -> str:
        """Return the currently active provider key ('gemini', 'openai', or 'ollama')."""
        return self._active_mode

    def get_provider(self) -> BaseProvider:
        """Return the active BaseProvider instance."""
        return self._providers[self._active_mode]

    def switch_provider(self, mode: str) -> BaseProvider:
        """Switch the active provider mode and return the new provider."""
        self._active_mode = self._validate_mode(mode)
        return self.get_provider()
