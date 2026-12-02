"""Cloud AI provider using Google's official `google-genai` Python SDK."""

from __future__ import annotations

from typing import Any, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
)


class GeminiProvider(BaseProvider):
    """Google Gemini cloud provider backed by the official `google-genai` SDK."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else ""
        self._model = model.strip()
        self._client = client

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return "gemini"

    @property
    def model(self) -> str:
        """Return configured Gemini model name."""
        return self._model

    def _get_client(self) -> Any:
        """Lazily construct the Google GenAI client when needed."""
        if not self._api_key:
            raise ProviderError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your .env file."
            )
        if not self._model:
            raise ProviderError(
                "Gemini model is not configured. Set GEMINI_MODEL in your .env file."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    @staticmethod
    def _build_payload(
        messages: Sequence[ChatMessage],
    ) -> tuple[list[types.Content], types.GenerateContentConfig | None]:
        """Convert ChatMessage history to Gemini Content objects and optional config."""
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content.strip():
                    system_parts.append(msg.content.strip())
                continue

            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
                )
            )

        if not contents:
            raise ProviderError("Cannot generate a response without at least one user message.")

        config = (
            types.GenerateContentConfig(system_instruction="\n\n".join(system_parts))
            if system_parts
            else None
        )
        return contents, config

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to the Gemini API via `google-genai`."""
        if not messages:
            raise ProviderError("Cannot generate a response from empty messages.")

        client = self._get_client()
        contents, config = self._build_payload(messages)

        try:
            response = client.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            code = getattr(exc, "code", None)
            if code in (400, 404):
                raise ProviderError(
                    f"Gemini API error ({code}) for model '{self._model}'. "
                    "Verify GEMINI_MODEL and your request parameters."
                ) from exc
            if code in (401, 403):
                raise ProviderError(
                    f"Gemini authentication failed ({code}). "
                    "Verify GEMINI_API_KEY in your .env file."
                ) from exc
            raise ProviderError(
                f"Gemini API request failed (status={code or 'unknown'})."
            ) from exc
        except Exception as exc:
            raise ProviderError(
                f"Unexpected error calling Gemini ({type(exc).__name__})."
            ) from exc

        text = getattr(response, "text", None)
        if not text or not str(text).strip():
            raise ProviderError("Gemini returned an empty response.")

        return ProviderResponse(
            content=str(text).strip(),
            model=self._model,
            provider=self.name,
        )
