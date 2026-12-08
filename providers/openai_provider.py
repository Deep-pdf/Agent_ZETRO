"""Cloud AI provider using the official OpenAI Python SDK and Responses API."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

import openai
from openai import OpenAI, OpenAIError

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
    ToolCall,
)

_KEY_REDACT_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")


def _sanitize_error_text(text: str) -> str:
    return _KEY_REDACT_RE.sub("sk-***REDACTED***", (text or "").strip())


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

    def supports_tools(self) -> bool:
        """OpenAI Responses API models support native function calling."""
        return True

    def supports_vision(self) -> bool:
        low = self._model.lower()
        return any(tok in low for tok in ("gpt-4o", "gpt-4.1", "gpt-5", "o1", "o3", "o4", "vision"))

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

    @staticmethod
    def _convert_tools(tools: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if not tools:
            return None
        converted: list[dict[str, Any]] = []
        for item in tools:
            fn = item.get("function") if isinstance(item, dict) else None
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            converted.append(
                {
                    "type": "function",
                    "name": name,
                    "description": str(fn.get("description", "")),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        return converted or None

    @staticmethod
    def _convert_messages(messages: Sequence[ChatMessage]) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        payload: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "system":
                if msg.content.strip():
                    system_parts.append(msg.content.strip())
                continue
            if msg.role == "tool":
                payload.append(
                    {
                        "type": "function_call_output",
                        "call_id": msg.tool_call_id or msg.tool_name or "call_1",
                        "output": msg.content,
                    }
                )
            elif msg.role == "assistant" and msg.tool_calls:
                for tc in msg.tool_calls:
                    payload.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id or tc.name,
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        }
                    )
            else:
                imgs = [img for img in (getattr(msg, "images", ()) or ()) if img.resolved_bytes()]
                if imgs and msg.role == "user":
                    content_items: list[dict[str, Any]] = [{"type": "input_text", "text": msg.content}]
                    for img in imgs:
                        b64 = img.to_base64()
                        content_items.append(
                            {
                                "type": "input_image",
                                "image_url": f"data:{img.mime_type or 'image/png'};base64,{b64}",
                            }
                        )
                    payload.append({"role": msg.role, "content": content_items})
                else:
                    payload.append({"role": msg.role, "content": msg.content})
        instructions = "\n\n".join(system_parts) if system_parts else None
        return instructions, payload

    def _format_openai_error(self, exc: OpenAIError) -> ProviderError:
        """Map OpenAI SDK exceptions to accurate, secret-free ProviderError messages."""
        detail = _sanitize_error_text(str(getattr(exc, "message", None) or str(exc)))
        if isinstance(exc, openai.AuthenticationError):
            return ProviderError(
                "OpenAI authentication failed (invalid API key). Verify OPENAI_API_KEY in your .env file."
            )
        if isinstance(exc, openai.PermissionDeniedError):
            return ProviderError(f"OpenAI permission denied: {detail or 'Check account permissions.'}")
        if isinstance(exc, openai.NotFoundError):
            return ProviderError(
                f"OpenAI model '{self._model}' is unavailable or not found. Verify OPENAI_MODEL in your .env file."
            )
        if isinstance(exc, openai.RateLimitError):
            low = detail.lower()
            if "quota" in low or "billing" in low:
                return ProviderError(f"OpenAI quota exceeded (HTTP 429): {detail}")
            return ProviderError(f"OpenAI rate limit reached (HTTP 429): {detail or 'Retry shortly.'}")
        if isinstance(exc, openai.BadRequestError):
            return ProviderError(f"OpenAI request rejected (HTTP 400): {detail or 'Invalid request.'}")
        if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
            return ProviderError(
                "Network error or timeout while contacting OpenAI API. Check your internet connection."
            )
        if isinstance(exc, openai.InternalServerError):
            return ProviderError("OpenAI service is temporarily unavailable (5xx). Please try again.")
        return ProviderError(
            f"OpenAI request failed ({type(exc).__name__}): {detail or 'Check network, model, and API key.'}"
        )

    def test_connection(self) -> ProviderResponse:
        """Make a real minimal request to verify OpenAI API connectivity and model execution."""
        return self.generate([ChatMessage(role="user", content="Reply with exactly: OK")])

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to the OpenAI Responses API."""
        return self.generate_with_tools(messages, tools=None)

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        """Send conversation messages (and optional tool schemas) to OpenAI Responses API."""
        if not messages:
            raise ProviderError("Cannot generate a response from empty messages.")

        client = self._get_client()
        instructions, payload = self._convert_messages(messages)
        if not payload:
            raise ProviderError("Cannot generate a response without at least one user message.")
        openai_tools = self._convert_tools(tools)

        try:
            kwargs: dict[str, Any] = {"model": self._model, "input": payload}
            if instructions:
                kwargs["instructions"] = instructions
            if openai_tools:
                kwargs["tools"] = openai_tools
            response = client.responses.create(**kwargs)
        except OpenAIError as exc:
            raise self._format_openai_error(exc) from exc
        except (TimeoutError, ConnectionError, OSError) as exc:
            raise ProviderError(
                f"Network error contacting OpenAI ({type(exc).__name__})."
            ) from exc
        except Exception as exc:
            raise ProviderError(
                f"Unexpected error calling OpenAI ({type(exc).__name__})."
            ) from exc

        tool_calls: list[ToolCall] = []
        for idx, item in enumerate(getattr(response, "output", None) or []):
            if getattr(item, "type", None) != "function_call":
                continue
            name = str(getattr(item, "name", "") or "").strip()
            if not name:
                continue
            raw_args = getattr(item, "arguments", "{}")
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
            call_id = str(getattr(item, "call_id", "") or f"openai_call_{idx + 1}")
            tool_calls.append(ToolCall(id=call_id, name=name, arguments=args))

        text = getattr(response, "output_text", None)
        cleaned_text = str(text).strip() if text else ""
        if not cleaned_text and not tool_calls:
            raise ProviderError("OpenAI returned an empty response.")

        return ProviderResponse(
            content=cleaned_text,
            model=self._model,
            provider=self.name,
            tool_calls=tuple(tool_calls),
            supports_native_tools=True,
        )
