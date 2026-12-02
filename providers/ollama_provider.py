"""Local AI provider using Ollama's local HTTP API via Python's standard library."""

from __future__ import annotations

import json
from typing import Sequence
import urllib.error
import urllib.request

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class OllamaProvider(BaseProvider):
    """Local LLM provider communicating with an Ollama server over HTTP."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120.0,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._model = model.strip()
        self._timeout = timeout

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return "local"

    @property
    def model(self) -> str:
        """Return configured Ollama model name."""
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to Ollama's `/api/chat` endpoint."""
        if not messages:
            raise ProviderError("Cannot generate a response from empty messages.")
        if not self._base_url:
            raise ProviderError(
                "Ollama base URL is not configured. Set OLLAMA_BASE_URL in your .env file."
            )
        if not self._model:
            raise ProviderError(
                "Ollama model is not configured. Set OLLAMA_MODEL in your .env file."
            )

        endpoint = f"{self._base_url}/api/chat"
        body = json.dumps(
            {
                "model": self._model,
                "messages": [msg.to_dict() for msg in messages],
                "stream": False,
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            url=endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as resp:
                raw_data = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise ProviderError(
                f"Ollama returned HTTP {exc.code} for model '{self._model}'. "
                f"Verify the model is pulled ('ollama pull {self._model}')."
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(
                f"Could not connect to Ollama at {self._base_url}. "
                "Ensure Ollama is installed and running ('ollama serve')."
            ) from exc
        except TimeoutError as exc:
            raise ProviderError(
                f"Ollama request timed out after {self._timeout:.0f}s."
            ) from exc
        except Exception as exc:
            raise ProviderError(
                f"Unexpected error communicating with Ollama ({type(exc).__name__})."
            ) from exc

        try:
            parsed = json.loads(raw_data)
        except json.JSONDecodeError as exc:
            raise ProviderError("Ollama returned invalid JSON.") from exc

        if isinstance(parsed, dict) and parsed.get("error"):
            raise ProviderError(f"Ollama error: {parsed['error']}")

        message = parsed.get("message") if isinstance(parsed, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not content or not str(content).strip():
            raise ProviderError("Ollama returned an empty response.")

        return ProviderResponse(
            content=str(content).strip(),
            model=self._model,
            provider=self.name,
        )
