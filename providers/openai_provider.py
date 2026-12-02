"""Cloud AI provider using the official OpenAI Python SDK and Responses API."""

from __future__ import annotations

from typing import Any, Sequence

from openai import OpenAI, OpenAIError

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class OpenAIProvider(BaseProvider):
    """OpenAI cloud provider backed by the official OpenAI Responses API."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        client: Any | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key.strip() if api_key else ""
        self._model = model.strip()
        self._timeout = timeout
        self._client = client

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return "cloud"

    @property
    def model(self) -> str:
        """Return configured OpenAI model name."""
        return self._model

    def _get_client(self) -> Any:
        """Lazily construct the OpenAI client when needed."""
        if not self._api_key:
            raise ProviderError(
                "OpenAI API key is missing. Set OPENAI_API_KEY in your .env file."
            )
        if not self._model:
            raise ProviderError(
                "OpenAI model is not configured. Set OPENAI_MODEL in your .env file."
            )
        if self._client is None:
            self._client = OpenAI(api_key=self._api_key, timeout=self._timeout)
        return self._client

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to the OpenAI Responses API."""
        if not messages:
            raise ProviderError("Cannot generate a response from empty messages.")

        client = self._get_client()
        payload = [msg.to_dict() for msg in messages]

        try:
            response = client.responses.create(
                model=self._model,
                input=payload,
            )
        except OpenAIError as exc:
            raise ProviderError(
                f"OpenAI request failed ({type(exc).__name__}). "
                "Check your network connection, model name, and API key."
            ) from exc
        except Exception as exc:
            raise ProviderError(
                f"Unexpected error calling OpenAI ({type(exc).__name__})."
            ) from exc

        text = getattr(response, "output_text", None)
        if not text or not str(text).strip():
            raise ProviderError("OpenAI returned an empty response.")

        return ProviderResponse(
            content=str(text).strip(),
            model=self._model,
            provider=self.name,
        )
