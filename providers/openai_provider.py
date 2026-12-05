"""Cloud AI provider using the official OpenAI Python SDK and Responses API."""

from __future__ import annotations

import json
from typing import Any, Sequence

from openai import OpenAI, OpenAIError

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
    ToolCall,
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
    def _convert_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for msg in messages:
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
                payload.append({"role": msg.role, "content": msg.content})
        return payload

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
        payload = self._convert_messages(messages)
        openai_tools = self._convert_tools(tools)

        try:
            kwargs: dict[str, Any] = {"model": self._model, "input": payload}
            if openai_tools:
                kwargs["tools"] = openai_tools
            response = client.responses.create(**kwargs)
        except OpenAIError as exc:
            raise ProviderError(
                f"OpenAI request failed ({type(exc).__name__}). "
                "Check your network connection, model name, and API key."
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
