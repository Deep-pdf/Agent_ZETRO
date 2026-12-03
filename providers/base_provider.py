"""Common provider interface and shared data types for ZETRO AI providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ChatMessage:
    """A single conversational message exchanged with an AI provider."""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        """Serialize message to a standard role/content dictionary."""
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized response returned by any ZETRO AI provider."""

    content: str
    model: str
    provider: str
    routing_reason: str = ""


class ProviderError(Exception):
    """Raised when an AI provider cannot complete a request."""


class BaseProvider(ABC):
    """Abstract base class for interchangeable cloud and local AI providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this provider (e.g. 'cloud' or 'local')."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Configured model name used by this provider."""

    @abstractmethod
    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Generate a response from the provider given conversation messages.

        Args:
            messages: Ordered sequence of ChatMessage objects.

        Returns:
            A normalized ProviderResponse.

        Raises:
            ProviderError: If configuration is invalid or the request fails.
        """
