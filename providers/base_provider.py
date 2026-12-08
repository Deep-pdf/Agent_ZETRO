"""Common provider interface and shared data types for ZETRO AI providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class ImageAttachment:
    """Multimodal image payload attached to a ChatMessage."""

    mime_type: str = "image/png"
    data_bytes: bytes = b""
    file_path: str = ""

    def resolved_bytes(self) -> bytes:
        if self.data_bytes:
            return self.data_bytes
        if self.file_path:
            p = Path(self.file_path)
            if p.is_file():
                return p.read_bytes()
        return b""

    def to_base64(self) -> str:
        raw = self.resolved_bytes()
        return base64.b64encode(raw).decode("ascii") if raw else ""


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool invocation emitted by any AI provider."""

    name: str
    arguments: dict[str, Any]
    id: str = ""
    thought_signature: bytes | None = None
    operation_id: str = ""
    task_id: str = ""


@dataclass(frozen=True)
class ChatMessage:
    """A single conversational message exchanged with an AI provider."""

    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str = ""
    tool_call_id: str = ""
    images: tuple[ImageAttachment, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize message to a standard role/content dictionary."""
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in self.tool_calls
            ]
        if self.tool_name:
            payload["tool_name"] = self.tool_name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        return payload


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized response returned by any ZETRO AI provider."""

    content: str
    model: str
    provider: str
    routing_reason: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    supports_native_tools: bool = True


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
        """Generate a response from the provider given conversation messages."""

    def supports_vision(self) -> bool:
        """Return True only when this provider/model natively accepts image inputs."""
        return False

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        """Generate a response with optional JSON tool schemas.

        Providers supporting native tool calling override this method.
        Default implementation falls back to `generate(messages)`.
        """
        return self.generate(messages)
