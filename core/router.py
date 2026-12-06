"""AI provider router for ZETRO.

Supports manual provider selection ('gemini', 'openai', 'ollama', plus legacy
aliases 'cloud' -> 'openai' and 'local' -> 'ollama') as well as 'auto' mode
using lightweight local task classification and fallback handling.
"""

from __future__ import annotations

from dataclasses import dataclass
import socket
from typing import Callable

from config.settings import Settings
from core.classifier import RoutingRules, TaskClassifier
from core.discovery import ConnectionStatus, DiscoverySnapshot
from providers.base_provider import BaseProvider, ProviderError
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider

# Models verified as zero-cost for ZETRO's FREE MODE ONLY guard.
# Ollama local models are always free on the user's own hardware.
FREE_VERIFIED_MODELS: dict[str, frozenset[str]] = {
    "gemini": frozenset({"gemini-2.5-flash-lite", "gemini-2.5-flash"}),
    "groq": frozenset({"llama-3.1-8b-instant", "llama-3.3-70b-versatile"}),
}

PROVIDER_ALIASES: dict[str, str] = {
    "cloud": "openai",
    "local": "ollama",
}

_UNAVAILABLE_STATUSES: frozenset[str] = frozenset(
    {
        ConnectionStatus.NOT_CONFIGURED,
        ConnectionStatus.DISCONNECTED,
        ConnectionStatus.NETWORK_ERROR,
        ConnectionStatus.AUTHENTICATION_FAILED,
        ConnectionStatus.MODEL_NOT_INSTALLED,
        ConnectionStatus.MODEL_UNAVAILABLE,
        ConnectionStatus.NO_LOCAL_MODELS,
        ConnectionStatus.QUOTA_EXCEEDED,
        ConnectionStatus.SECURE_STORAGE_ERROR,
        ConnectionStatus.ERROR,
    }
)


def default_internet_check(timeout: float = 1.0) -> bool:
    """Lightweight TCP check to determine if internet connectivity is available."""
    try:
        with socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass(frozen=True)
class RoutingDecision:
    """Selected primary provider, fallback chain, and human-readable reason."""

    provider_key: str
    provider: BaseProvider
    reason: str
    fallback_order: tuple[str, ...] = ()


class AIRouter:
    """Routes requests to the selected provider or classifies in AUTO mode."""

    def __init__(
        self,
        settings: Settings,
        providers: dict[str, BaseProvider] | None = None,
        routing_rules: RoutingRules | None = None,
        internet_check_fn: Callable[[], bool] | None = None,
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
                "groq": GroqProvider(
                    api_key=settings.groq_api_key,
                    model=settings.groq_model,
                ),
                "ollama": OllamaProvider(
                    base_url=settings.ollama_base_url,
                    model=settings.ollama_model,
                ),
            }
        )
        self._classifier = TaskClassifier(rules=routing_rules)
        self._internet_check = (
            internet_check_fn if internet_check_fn is not None else default_internet_check
        )
        self._availability: DiscoverySnapshot | None = None
        self._active_mode = self._validate_mode(settings.provider)

    def _validate_mode(self, mode: str) -> str:
        """Validate and normalize provider mode ('auto' or a configured provider)."""
        normalized = mode.strip().lower()
        if normalized == "auto":
            return "auto"
        canonical = PROVIDER_ALIASES.get(normalized, normalized)
        if canonical not in self._providers:
            supported = ", ".join(["auto", *sorted(self._providers.keys())])
            raise ProviderError(
                f"Invalid provider '{mode}'. Supported providers: {supported}."
            )
        return canonical

    @property
    def active_mode(self) -> str:
        """Return active mode ('auto', 'gemini', 'openai', or 'ollama')."""
        return self._active_mode

    def update_availability(self, snapshot: DiscoverySnapshot) -> None:
        """Update cached provider availability from DiscoverySnapshot."""
        self._availability = snapshot

    def _is_provider_ready(self, key: str) -> bool:
        """Return True if the provider is enabled, allowed in Free Mode, and ready."""
        if key not in self._providers:
            return False
        if key in self._settings.disabled_providers:
            return False
        if self._settings.free_mode_only and key != "ollama":
            prov_model = self._providers[key].model.strip().lower()
            allowed_free = FREE_VERIFIED_MODELS.get(key, frozenset())
            if prov_model not in allowed_free:
                return False
        if self._availability is None:
            # Without a snapshot, check basic configuration for cloud keys.
            if key == "gemini":
                return self._settings.has_gemini_key and bool(self._settings.gemini_model.strip())
            if key == "openai":
                return self._settings.has_openai_key and bool(self._settings.openai_model.strip())
            if key == "groq":
                return self._settings.has_groq_key and bool(self._settings.groq_model.strip())
            return True

        status_obj = {
            "gemini": self._availability.gemini,
            "openai": self._availability.openai,
            "groq": self._availability.groq,
            "ollama": self._availability.ollama,
        }.get(key)
        if status_obj is None:
            return False
        return status_obj.status not in _UNAVAILABLE_STATUSES

    def get_provider(self, key: str | None = None) -> BaseProvider:
        """Return a specific provider or a sensible default in AUTO mode."""
        if key is not None:
            return self._providers[key]
        if self._active_mode != "auto":
            return self._providers[self._active_mode]
        for candidate in ("ollama", "groq", "gemini", "openai"):
            if candidate in self._providers and self._is_provider_ready(candidate):
                return self._providers[candidate]
        first_key = next(iter(self._providers))
        return self._providers[first_key]

    def switch_provider(self, mode: str) -> BaseProvider:
        """Switch the active mode ('auto' or a specific provider)."""
        self._active_mode = self._validate_mode(mode)
        return self.get_provider()

    def resolve_for_query(self, query: str) -> RoutingDecision:
        """Determine which provider should handle `query` and its fallback chain."""
        if self._active_mode != "auto":
            return RoutingDecision(
                provider_key=self._active_mode,
                provider=self._providers[self._active_mode],
                reason=f"Manual override: {self._active_mode.upper()}",
                fallback_order=(),
            )

        is_online = self._internet_check()
        classification = self._classifier.classify(query, is_online=is_online)
        preferred = classification.target_provider
        reason = classification.reason

        if not is_online:
            preferred = "ollama"
            reason = "Offline mode detected -> Ollama"
            candidates = [k for k in ("ollama", "groq", "gemini", "openai") if k in self._providers]
        else:
            candidates = [preferred]
            for alt in ("ollama", "groq", "gemini", "openai"):
                if alt in self._providers and alt not in candidates:
                    candidates.append(alt)

        # If the preferred provider is known unavailable, promote the first ready one.
        ready_candidates = [k for k in candidates if self._is_provider_ready(k)]
        if ready_candidates:
            chosen = ready_candidates[0]
            if chosen != preferred:
                reason = f"{reason} (preferred unavailable -> {chosen.upper()})"
            fallbacks = tuple(k for k in candidates if k != chosen and self._is_provider_ready(k))
        else:
            chosen = candidates[0]
            fallbacks = tuple(k for k in candidates if k != chosen)

        return RoutingDecision(
            provider_key=chosen,
            provider=self._providers[chosen],
            reason=reason,
            fallback_order=fallbacks,
        )
