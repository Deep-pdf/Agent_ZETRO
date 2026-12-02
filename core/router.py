"""AI provider router for ZETRO.

Selects between cloud (OpenAI) and local (Ollama) providers based on explicit
configuration or user selection. Automatic routing is not enabled in Phase 2.
"""

from __future__ import annotations

from config.settings import Settings, VALID_PROVIDERS
from providers.base_provider import BaseProvider, ProviderError
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider


class AIRouter:
    """Routes requests to the currently selected AI provider ('cloud' or 'local')."""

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
                "cloud": OpenAIProvider(
                    api_key=settings.openai_api_key,
                    model=settings.openai_model,
                ),
                "local": OllamaProvider(
                    base_url=settings.ollama_base_url,
                    model=settings.ollama_model,
                ),
            }
        )
        self._active_mode = self._validate_mode(settings.provider)

    def _validate_mode(self, mode: str) -> str:
        """Validate and normalize provider mode name."""
        normalized = mode.strip().lower()
        if normalized not in VALID_PROVIDERS or normalized not in self._providers:
            supported = ", ".join(sorted(self._providers.keys()))
            raise ProviderError(
                f"Invalid provider '{mode}'. Supported providers: {supported}."
            )
        return normalized

    @property
    def active_mode(self) -> str:
        """Return the currently active provider mode ('cloud' or 'local')."""
        return self._active_mode

    def get_provider(self) -> BaseProvider:
        """Return the active BaseProvider instance."""
        return self._providers[self._active_mode]

    def switch_provider(self, mode: str) -> BaseProvider:
        """Switch the active provider mode and return the new provider."""
        self._active_mode = self._validate_mode(mode)
        return self.get_provider()
