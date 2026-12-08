"""Local AI provider using Ollama's local HTTP API via Python's standard library."""

from __future__ import annotations

import json
import logging
from typing import Any, Sequence
import urllib.error
import urllib.request

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
    ToolCall,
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
        self._capabilities_cache: dict[str, frozenset[str]] = {}
        self._logger = logging.getLogger("zetro.providers.ollama")

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return "local"

    @property
    def model(self) -> str:
        """Return configured Ollama model name."""
        return self._model

    def get_capabilities(self) -> frozenset[str]:
        """Query Ollama `/api/show` for the configured model's capabilities."""
        if not self._base_url or not self._model:
            return frozenset()
        cached = self._capabilities_cache.get(self._model)
        if cached is not None:
            return cached

        endpoint = f"{self._base_url}/api/show"
        body = json.dumps({"model": self._model}).encode("utf-8")
        request = urllib.request.Request(
            url=endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            caps = data.get("capabilities") if isinstance(data, dict) else None
            result = (
                frozenset(str(c).strip().lower() for c in caps if str(c).strip())
                if isinstance(caps, list)
                else frozenset()
            )
        except Exception as exc:
            self._logger.debug("Could not inspect Ollama capabilities for %s: %s", self._model, exc)
            result = frozenset()

        self._capabilities_cache[self._model] = result
        return result

    def supports_tools(self) -> bool:
        """Return True if the active Ollama model advertises native `tools` capability."""
        return "tools" in self.get_capabilities()

    def supports_vision(self) -> bool:
        """Return True if the active Ollama model supports image inputs."""
        if "vision" in self.get_capabilities():
            return True
        low = self._model.lower()
        return any(tok in low for tok in ("llava", "gemma3", "vision", "vl", "minicpm-v", "moondream", "bakllava"))

    @staticmethod
    def _serialize_message(msg: ChatMessage) -> dict[str, Any]:
        if msg.role == "tool":
            payload: dict[str, Any] = {
                "role": "tool",
                "content": msg.content,
            }
            if msg.tool_name:
                payload["tool_name"] = msg.tool_name
            return payload
        if msg.tool_calls:
            return {
                "role": msg.role,
                "content": msg.content,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        payload: dict[str, Any] = {"role": msg.role, "content": msg.content}
        encoded_imgs = [img.to_base64() for img in (getattr(msg, "images", ()) or ()) if img.resolved_bytes()]
        if encoded_imgs:
            payload["images"] = encoded_imgs
        return payload

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        endpoint = f"{self._base_url}/api/chat"
        body = json.dumps(payload).encode("utf-8")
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
            detail = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")
                err_json = json.loads(err_body)
                if isinstance(err_json, dict) and err_json.get("error"):
                    detail = f" ({err_json['error']})"
            except Exception:
                detail = ""
            raise ProviderError(
                f"Ollama returned HTTP {exc.code} for model '{self._model}'{detail}. "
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
        if not isinstance(parsed, dict):
            raise ProviderError("Ollama returned an unexpected response format.")
        return parsed

    @staticmethod
    def _parse_tool_calls(message: dict[str, Any]) -> tuple[ToolCall, ...]:
        raw_calls = message.get("tool_calls")
        if not isinstance(raw_calls, list):
            return ()
        calls: list[ToolCall] = []
        for idx, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            fn = item.get("function")
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            raw_args = fn.get("arguments", {})
            args: dict[str, Any]
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args)
                    args = loaded if isinstance(loaded, dict) else {"__invalid__": raw_args}
                except json.JSONDecodeError:
                    args = {"__invalid_json__": raw_args}
            else:
                args = {}
            call_id = str(item.get("id") or f"ollama_call_{idx + 1}")
            calls.append(ToolCall(id=call_id, name=name, arguments=args))
        return tuple(calls)

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to Ollama's `/api/chat` endpoint."""
        return self.generate_with_tools(messages, tools=None)

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        """Send messages to `/api/chat` using native tools when supported, or JSON fallback."""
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

        caps = self.get_capabilities()
        has_native_tools = "tools" in caps

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [self._serialize_message(msg) for msg in messages],
            "stream": False,
        }
        if "thinking" in caps:
            payload["think"] = False

        if tools:
            if has_native_tools:
                payload["tools"] = list(tools)
            else:
                payload["format"] = "json"

        parsed = self._post_chat(payload)
        message = parsed.get("message") if isinstance(parsed.get("message"), dict) else {}
        content = str(message.get("content") or "").strip()
        if "</think>" in content:
            content = content.split("</think>")[-1].strip()
        tool_calls = self._parse_tool_calls(message)

        if not content and not tool_calls:
            raise ProviderError("Ollama returned an empty response.")

        return ProviderResponse(
            content=content,
            model=self._model,
            provider=self.name,
            tool_calls=tool_calls,
            supports_native_tools=has_native_tools,
        )
