"""Cloud AI provider using Groq's official `groq` Python SDK."""

from __future__ import annotations

import json
import logging
from typing import Any, Iterator, Sequence

import groq

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
    ToolCall,
)
from security.credential_manager import redact_secrets

# Known Groq models that support native OpenAI-compatible tool calling.
_TOOL_CAPABLE_PREFIXES: tuple[str, ...] = (
    "llama-3.3",
    "llama-3.1",
    "llama3-groq",
    "qwen",
    "openai/gpt-oss",
    "meta-llama/llama-4",
    "deepseek-r1-distill",
)

# Models known NOT to support native tool calling (e.g. whisper audio, guard, compound/preview text-only).
_NON_TOOL_TOKENS: tuple[str, ...] = (
    "whisper",
    "guard",
    "tts",
)


def is_groq_tool_capable_model(model_name: str) -> bool:
    """Return True if `model_name` is known to support native Groq tool calling."""
    low = (model_name or "").strip().lower()
    if not low or any(tok in low for tok in _NON_TOOL_TOKENS):
        return False
    return any(low.startswith(pref) for pref in _TOOL_CAPABLE_PREFIXES)


class GroqProvider(BaseProvider):
    """Groq cloud provider backed by the official `groq` Python SDK."""

    def __init__(
        self,
        api_key: str | None,
        model: str = "llama-3.3-70b-versatile",
        client: Any | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._api_key = api_key.strip() if api_key else ""
        self._model = model.strip()
        self._client = client
        self._timeout = timeout
        self._logger = logging.getLogger("zetro.providers.groq")

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return "groq"

    @property
    def model(self) -> str:
        """Return configured Groq model name."""
        return self._model

    def supports_tools(self) -> bool:
        """Return True only when the selected Groq model supports native tool calling."""
        return is_groq_tool_capable_model(self._model)

    def supports_vision(self) -> bool:
        """Groq only supports image inputs on dedicated vision models."""
        low = (self._model or "").strip().lower()
        return any(tok in low for tok in ("vision", "llama-4"))

    def _get_client(self) -> Any:
        if not self._api_key:
            raise ProviderError(
                "Groq API key is missing. Save your Groq key in Settings -> Cloud AI Providers."
            )
        if not self._model:
            raise ProviderError(
                "Groq model is not configured. Select a Groq model in Settings."
            )
        if self._client is None:
            self._client = groq.Groq(
                api_key=self._api_key,
                timeout=self._timeout,
                max_retries=0,
            )
        return self._client

    def list_models(self) -> list[str]:
        """Discover available models from Groq `/openai/v1/models`."""
        client = self._get_client()
        try:
            resp = client.models.list()
            items = getattr(resp, "data", None) or []
            names = [
                str(getattr(m, "id", "")).strip()
                for m in items
                if str(getattr(m, "id", "")).strip()
                and not any(tok in str(getattr(m, "id", "")).lower() for tok in _NON_TOOL_TOKENS)
            ]
            return sorted(names)
        except groq.GroqError as exc:
            raise self._format_groq_error(exc) from exc

    @staticmethod
    def _serialize_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                serialized.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or msg.tool_name or "call_1",
                        "name": msg.tool_name or "tool",
                        "content": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                serialized.append(
                    {
                        "role": "assistant",
                        "content": msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id or f"groq_call_{idx + 1}",
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for idx, tc in enumerate(msg.tool_calls)
                        ],
                    }
                )
            else:
                serialized.append({"role": msg.role, "content": msg.content})
        return serialized

    def _format_groq_error(self, exc: groq.GroqError) -> ProviderError:
        """Map Groq SDK exceptions to accurate, secret-free ProviderError messages."""
        status_code = getattr(exc, "status_code", None)
        detail = redact_secrets(str(getattr(exc, "message", None) or str(exc)))

        if isinstance(exc, groq.AuthenticationError) or status_code == 401:
            return ProviderError(
                "Groq authentication failed (HTTP 401). Verify your Groq API key in Settings."
            )
        if isinstance(exc, groq.PermissionDeniedError) or status_code == 403:
            return ProviderError(
                f"Groq permission denied (HTTP 403): {detail or 'Access forbidden for this key/account.'}"
            )
        if isinstance(exc, groq.NotFoundError) or status_code == 404:
            return ProviderError(
                f"Groq model '{self._model}' is unavailable or not found (HTTP 404)."
            )
        if status_code == 413:
            return ProviderError(
                "Groq request payload too large (HTTP 413). Reduce prompt or context size."
            )
        if isinstance(exc, groq.RateLimitError) or status_code == 429:
            return ProviderError(
                f"Groq rate limit or quota exceeded (HTTP 429): {detail or 'Retry shortly.'}"
            )
        if isinstance(exc, groq.BadRequestError) or status_code == 400:
            return ProviderError(
                f"Groq request rejected (HTTP 400): {detail or 'Invalid request or unsupported parameter.'}"
            )
        if isinstance(exc, (groq.APIConnectionError, groq.APITimeoutError)):
            return ProviderError(
                "Network error or timeout while contacting Groq API. Check your internet connection."
            )
        if isinstance(exc, groq.InternalServerError) or (
            isinstance(status_code, int) and status_code >= 500
        ):
            return ProviderError(
                f"Groq service is temporarily unavailable (HTTP {status_code or '5xx'}). Please try again."
            )
        return ProviderError(
            f"Groq API error ({type(exc).__name__}): {detail or 'Request failed.'}"
        )

    def test_connection(self) -> ProviderResponse:
        """Execute a real minimal request against Groq to verify key and model."""
        return self.generate([ChatMessage(role="user", content="Reply with exactly: OK")])

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to Groq chat completions."""
        return self.generate_with_tools(messages, tools=None)

    def generate_stream(self, messages: Sequence[ChatMessage]) -> Iterator[str]:
        """Stream response text chunks from Groq chat completions."""
        if not messages:
            raise ProviderError("Cannot stream a response from empty messages.")
        client = self._get_client()
        payload = self._serialize_messages(messages)
        try:
            stream = client.chat.completions.create(
                model=self._model,
                messages=payload,
                stream=True,
            )
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                text = getattr(delta, "content", None) if delta is not None else None
                if text:
                    yield str(text)
        except groq.GroqError as exc:
            raise self._format_groq_error(exc) from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise ProviderError(
                f"Network error streaming from Groq ({type(exc).__name__})."
            ) from exc

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        """Send messages to Groq using native tools when model supports it, or JSON fallback."""
        if not messages:
            raise ProviderError("Cannot generate a response from empty messages.")

        client = self._get_client()
        payload = self._serialize_messages(messages)
        native_supported = self.supports_tools()

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": payload,
            "stream": False,
        }
        if tools:
            if native_supported:
                kwargs["tools"] = list(tools)
                kwargs["tool_choice"] = "auto"
            else:
                kwargs["response_format"] = {"type": "json_object"}

        try:
            response = client.chat.completions.create(**kwargs)
        except groq.GroqError as exc:
            raise self._format_groq_error(exc) from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise ProviderError(
                f"Network error contacting Groq ({type(exc).__name__})."
            ) from exc
        except Exception as exc:
            raise ProviderError(
                f"Unexpected error calling Groq ({type(exc).__name__})."
            ) from exc

        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ProviderError("Groq returned no choices.")
        message = getattr(choices[0], "message", None)
        content = str(getattr(message, "content", None) or "").strip()

        raw_calls = getattr(message, "tool_calls", None) or []
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = getattr(tc, "function", None)
            if fn is None and isinstance(tc, dict):
                fn = tc.get("function")
            if fn is None:
                continue
            name = str(
                getattr(fn, "name", None) or (fn.get("name") if isinstance(fn, dict) else "") or ""
            ).strip()
            if not name:
                continue
            raw_args = (
                getattr(fn, "arguments", None)
                if not isinstance(fn, dict)
                else fn.get("arguments")
            )
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args)
                    args = loaded if isinstance(loaded, dict) else {}
                except json.JSONDecodeError:
                    args = {}
            else:
                args = {}
            call_id = str(
                getattr(tc, "id", None)
                or (tc.get("id") if isinstance(tc, dict) else "")
                or f"groq_call_{idx + 1}"
            )
            parsed_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        if not content and not parsed_calls:
            raise ProviderError("Groq returned an empty response.")

        return ProviderResponse(
            content=content,
            model=self._model,
            provider=self.name,
            tool_calls=tuple(parsed_calls),
            supports_native_tools=native_supported,
        )
