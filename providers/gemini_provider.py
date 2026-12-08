"""Cloud AI provider using Google's official `google-genai` Python SDK."""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any, Callable, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from providers.base_provider import (
    BaseProvider,
    ChatMessage,
    ProviderError,
    ProviderResponse,
    ToolCall,
)

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
PERMANENT_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404})
DEFAULT_MAX_ATTEMPTS: int = 3
DEFAULT_INITIAL_DELAY: float = 1.0
DEFAULT_JITTER: float = 0.5


class GeminiProvider(BaseProvider):
    """Google Gemini cloud provider backed by the official `google-genai` SDK."""

    def __init__(
        self,
        api_key: str | None,
        model: str,
        client: Any | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        initial_delay: float = DEFAULT_INITIAL_DELAY,
        jitter: float = DEFAULT_JITTER,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key.strip() if api_key else ""
        self._model = model.strip()
        self._client = client
        # Bound attempts strictly to [1, 3] so requests never retry indefinitely.
        self._max_attempts = max(1, min(max_attempts, DEFAULT_MAX_ATTEMPTS))
        self._initial_delay = max(0.0, initial_delay)
        self._jitter = max(0.0, jitter)
        self._sleep = sleep_fn
        self._logger = logging.getLogger("zetro.providers.gemini")

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return "gemini"

    @property
    def model(self) -> str:
        """Return configured Gemini model name."""
        return self._model

    def supports_vision(self) -> bool:
        return True

    def _get_client(self) -> Any:
        """Lazily construct the Google GenAI client with SDK auto-retry disabled.

        `google-genai` defaults to 5 internal retry attempts; disabling it via
        `HttpRetryOptions(attempts=1)` prevents duplicate nested retries.
        """
        if not self._api_key:
            raise ProviderError(
                "Gemini API key is missing. Save your Gemini key in Settings -> Cloud AI Providers (or set GEMINI_API_KEY in .env)."
            )
        if not self._model:
            raise ProviderError(
                "Gemini model is not configured. Select a Gemini model in Settings (or set GEMINI_MODEL in .env)."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(
                    retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )
        return self._client

    @staticmethod
    def _convert_tools(tools: Sequence[dict[str, Any]] | None) -> list[types.Tool] | None:
        if not tools:
            return None
        declarations: list[types.FunctionDeclaration] = []
        for item in tools:
            fn = item.get("function") if isinstance(item, dict) else None
            if not isinstance(fn, dict):
                continue
            name = str(fn.get("name", "")).strip()
            if not name:
                continue
            declarations.append(
                types.FunctionDeclaration(
                    name=name,
                    description=str(fn.get("description", "")),
                    parameters=fn.get("parameters") or {"type": "object", "properties": {}},
                )
            )
        return [types.Tool(function_declarations=declarations)] if declarations else None

    @classmethod
    def _build_payload(
        cls,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[list[types.Content], types.GenerateContentConfig | None]:
        """Convert ChatMessage history to Gemini Content objects and optional config."""
        system_parts: list[str] = []
        contents: list[types.Content] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content.strip():
                    system_parts.append(msg.content.strip())
                continue

            if msg.role == "tool":
                try:
                    parsed_resp = json.loads(msg.content) if msg.content else {}
                except Exception:
                    parsed_resp = {"result": msg.content}
                if not isinstance(parsed_resp, dict):
                    parsed_resp = {"result": parsed_resp}
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=msg.tool_name or "tool",
                                response=parsed_resp,
                            )
                        ],
                    )
                )
                continue

            if msg.role == "assistant" and msg.tool_calls:
                parts: list[types.Part] = []
                for tc in msg.tool_calls:
                    if tc.thought_signature is not None:
                        parts.append(
                            types.Part(
                                function_call=types.FunctionCall(
                                    name=tc.name,
                                    args=dict(tc.arguments),
                                ),
                                thought_signature=tc.thought_signature,
                            )
                        )
                    else:
                        parts.append(
                            types.Part.from_function_call(
                                name=tc.name,
                                args=dict(tc.arguments),
                            )
                        )
                contents.append(types.Content(role="model", parts=parts))
                continue

            gemini_role = "model" if msg.role == "assistant" else "user"
            msg_parts: list[types.Part] = [types.Part.from_text(text=msg.content)]
            for img in getattr(msg, "images", ()) or ():
                raw = img.resolved_bytes()
                if raw:
                    msg_parts.append(
                        types.Part.from_bytes(
                            data=raw,
                            mime_type=img.mime_type or "image/png",
                        )
                    )
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=msg_parts,
                )
            )

        if not contents:
            raise ProviderError("Cannot generate a response without at least one user message.")

        gemini_tools = cls._convert_tools(tools)
        config_kwargs: dict[str, Any] = {}
        if system_parts:
            config_kwargs["system_instruction"] = "\n\n".join(system_parts)
        if gemini_tools:
            config_kwargs["tools"] = gemini_tools

        config = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        return contents, config

    def _compute_backoff(self, attempt: int) -> float:
        """Compute exponential backoff delay with random jitter for a retry."""
        base = self._initial_delay * (2 ** (attempt - 1))
        return base + random.uniform(0.0, self._jitter)

    @staticmethod
    def _is_retryable_exception(exc: Exception) -> bool:
        """Return True only for transient API or network/timeout errors."""
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            if code in PERMANENT_STATUS_CODES:
                return False
            return code in RETRYABLE_STATUS_CODES
        return isinstance(exc, (TimeoutError, ConnectionError, OSError))

    def _format_api_error(self, exc: genai_errors.APIError) -> ProviderError:
        """Map a Gemini APIError to a clear, accurate ProviderError without leaking secrets."""
        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None) or ""
        raw_msg = str(getattr(exc, "message", None) or str(exc) or "").strip()
        low_msg = raw_msg.lower()

        if code == 401 or "api_key" in low_msg or "api key" in low_msg:
            return ProviderError(
                f"Gemini authentication failed (HTTP {code or 401}). "
                "Verify GEMINI_API_KEY in your .env file."
            )
        if code == 403:
            return ProviderError(
                f"Gemini permission denied (HTTP 403{f', {status}' if status else ''}): "
                f"{raw_msg or 'Verify API key permissions and project billing.'}"
            )
        if code == 404 or (
            code == 400
            and any(
                tok in low_msg
                for tok in (
                    "is not found",
                    "not supported for generatecontent",
                    "unknown model",
                    "invalid model",
                    "model_not_found",
                )
            )
        ):
            return ProviderError(
                f"Gemini model '{self._model}' is unavailable or invalid (HTTP {code}). "
                "Verify GEMINI_MODEL in your .env file."
            )
        if code == 400:
            detail = raw_msg or "Invalid request payload or generation parameter."
            return ProviderError(
                f"Gemini request rejected (HTTP 400{f', {status}' if status else ''}): {detail}"
            )
        if code == 429:
            return ProviderError(
                "Gemini rate limit or quota exceeded (HTTP 429). "
                "Please wait a moment and try again."
            )
        if code in (500, 502, 503, 504):
            return ProviderError(
                f"Gemini service is temporarily overloaded or unavailable (HTTP {code}). "
                "Please try again in a moment."
            )
        return ProviderError(
            f"Gemini API request failed (HTTP {code or 'unknown'}): {raw_msg or 'Unknown error.'}"
        )

    def _format_unexpected_error(self, exc: Exception) -> ProviderError:
        """Map non-API exceptions to a clear ProviderError without leaking secrets."""
        if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
            return ProviderError(
                f"Network problem while contacting Gemini ({type(exc).__name__}). "
                "Check your internet connection and try again."
            )
        return ProviderError(
            f"Unexpected error calling Gemini ({type(exc).__name__})."
        )

    def generate(self, messages: Sequence[ChatMessage]) -> ProviderResponse:
        """Send conversation messages to the Gemini API with bounded retries."""
        return self.generate_with_tools(messages, tools=None)

    def generate_with_tools(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        """Send conversation messages (and optional tool schemas) to Gemini."""
        if not messages:
            raise ProviderError("Cannot generate a response from empty messages.")

        client = self._get_client()
        contents, config = self._build_payload(messages, tools=tools)

        last_exc: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
                break
            except Exception as exc:
                last_exc = exc
                status = getattr(exc, "code", None)
                detail = getattr(exc, "message", None) or str(exc)

                if self._is_retryable_exception(exc) and attempt < self._max_attempts:
                    delay = self._compute_backoff(attempt)
                    self._logger.warning(
                        "Gemini temporary failure (attempt %d/%d, status=%s, type=%s): %s. "
                        "Retrying in %.2fs.",
                        attempt,
                        self._max_attempts,
                        status or "n/a",
                        type(exc).__name__,
                        detail,
                        delay,
                    )
                    self._sleep(delay)
                    continue

                self._logger.error(
                    "Gemini request failed (attempt %d/%d, status=%s, type=%s): %s",
                    attempt,
                    self._max_attempts,
                    status or "n/a",
                    type(exc).__name__,
                    detail,
                )
                if isinstance(exc, genai_errors.APIError):
                    raise self._format_api_error(exc) from exc
                raise self._format_unexpected_error(exc) from exc
        else:  # pragma: no cover - defensive guard
            assert last_exc is not None
            raise self._format_unexpected_error(last_exc)

        tool_calls: list[ToolCall] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            content_obj = getattr(candidates[0], "content", None)
            parts_list = getattr(content_obj, "parts", None) or []
            for idx, part in enumerate(parts_list):
                fc = getattr(part, "function_call", None)
                if fc is None:
                    continue
                name = str(getattr(fc, "name", "") or "").strip()
                if not name:
                    continue
                args = getattr(fc, "args", None)
                arg_dict = dict(args) if isinstance(args, dict) else {}
                sig = getattr(part, "thought_signature", None)
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx + 1}",
                        name=name,
                        arguments=arg_dict,
                        thought_signature=sig,
                    )
                )

        if not tool_calls:
            raw_fc = getattr(response, "function_calls", None) or []
            for idx, fc in enumerate(raw_fc):
                name = str(getattr(fc, "name", "") or "").strip()
                if not name:
                    continue
                args = getattr(fc, "args", None)
                arg_dict = dict(args) if isinstance(args, dict) else {}
                tool_calls.append(ToolCall(id=f"gemini_call_{idx + 1}", name=name, arguments=arg_dict))

        text: str | None = None
        try:
            text = getattr(response, "text", None)
        except Exception:
            text = None

        cleaned_text = str(text).strip() if text else ""
        if not cleaned_text and not tool_calls:
            raise ProviderError("Gemini returned an empty response.")

        return ProviderResponse(
            content=cleaned_text,
            model=self._model,
            provider=self.name,
            tool_calls=tuple(tool_calls),
            supports_native_tools=True,
        )
