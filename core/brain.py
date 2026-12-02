"""Conversation engine for ZETRO.

Manages session conversation history, delegates inference to the active
provider via AIRouter, and handles provider errors gracefully.
"""

from __future__ import annotations

import logging

from core.router import AIRouter
from providers.base_provider import ChatMessage, ProviderError, ProviderResponse

DEFAULT_SYSTEM_PROMPT = (
    "You are ZETRO, a helpful, concise personal desktop AI assistant running on Windows 10. "
    "In this phase you are operating in chat-only mode without tool execution."
)


class ZetroBrain:
    """Maintains session conversation state and communicates with the AI router."""

    def __init__(
        self,
        router: AIRouter,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self._router = router
        self._logger = logging.getLogger("zetro.brain")
        self._history: list[ChatMessage] = []
        if system_prompt.strip():
            self._history.append(ChatMessage(role="system", content=system_prompt.strip()))
        self._system_prompt = system_prompt.strip()

    @property
    def active_provider_name(self) -> str:
        """Return the active provider mode ('cloud' or 'local')."""
        return self._router.active_mode

    @property
    def active_model_name(self) -> str:
        """Return the active provider's configured model name."""
        return self._router.get_provider().model

    @property
    def history(self) -> tuple[ChatMessage, ...]:
        """Return an immutable snapshot of the current session history."""
        return tuple(self._history)

    def switch_provider(self, mode: str) -> str:
        """Switch between 'cloud' and 'local' providers."""
        provider = self._router.switch_provider(mode)
        self._logger.info("Switched provider to %s (model: %s)", provider.name, provider.model)
        return f"Switched to {provider.name} provider (model: {provider.model})."

    def clear_history(self) -> None:
        """Reset conversation history while preserving the system prompt."""
        self._history.clear()
        if self._system_prompt:
            self._history.append(ChatMessage(role="system", content=self._system_prompt))

    def ask(self, user_message: str) -> ProviderResponse:
        """Send a user message to the active provider and update session history.

        Args:
            user_message: Non-empty text from the user.

        Returns:
            ProviderResponse containing the assistant's reply.

        Raises:
            ProviderError: If the message is empty or the provider fails.
        """
        cleaned = user_message.strip()
        if not cleaned:
            raise ProviderError("Message cannot be empty.")

        self._history.append(ChatMessage(role="user", content=cleaned))
        provider = self._router.get_provider()

        try:
            response = provider.generate(self._history)
        except ProviderError:
            # Roll back the unanswered user turn so history stays consistent.
            self._history.pop()
            raise
        except Exception as exc:
            self._history.pop()
            raise ProviderError(
                f"Unexpected error from {provider.name} provider ({type(exc).__name__})."
            ) from exc

        self._history.append(ChatMessage(role="assistant", content=response.content))
        return response
