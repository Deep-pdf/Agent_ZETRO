"""Regression tests for Gemini thought_signature preservation and HTTP error reporting."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors as genai_errors
import pytest

from providers.base_provider import ChatMessage, ProviderError, ToolCall
from providers.gemini_provider import GeminiProvider
from tools.builtin_tools import create_default_registry


def test_gemini_preserves_thought_signature_across_tool_turns() -> None:
    """GeminiProvider captures part.thought_signature and re-emits it on the next turn."""
    sig = b"sig_bytes_123"
    seen_contents: list = []

    class _FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, model, contents, config=None):
            self.calls += 1
            seen_contents.append(contents)
            if self.calls == 1:
                part = SimpleNamespace(
                    function_call=SimpleNamespace(name="get_datetime", args={}),
                    thought_signature=sig,
                )
                return SimpleNamespace(
                    text="",
                    candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))],
                    function_calls=[part.function_call],
                )
            return SimpleNamespace(text="Done", candidates=[], function_calls=[])

    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        client=SimpleNamespace(models=_FakeModels()),
    )
    schemas = create_default_registry().to_json_schemas()

    r1 = gp.generate_with_tools([ChatMessage(role="user", content="What time is it?")], tools=schemas)
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0].thought_signature == sig

    r2 = gp.generate_with_tools(
        [
            ChatMessage(role="user", content="What time is it?"),
            ChatMessage(role="assistant", content="", tool_calls=r1.tool_calls),
            ChatMessage(
                role="tool",
                content='{"success": true}',
                tool_name="get_datetime",
                tool_call_id=r1.tool_calls[0].id,
            ),
        ],
        tools=schemas,
    )
    assert r2.content == "Done"
    model_turn = seen_contents[1][1]
    assert model_turn.parts[0].thought_signature == sig


def test_gemini_error_reporting_distinguishes_http_400_causes() -> None:
    """HTTP 400 request errors must surface actual details instead of blaming the model."""
    mock_client = MagicMock()
    gp = GeminiProvider(api_key="test-key", model="gemini-3.5-flash-lite", client=mock_client)

    # 1. Invalid request format (HTTP 400) -> NOT "unavailable or invalid"
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        400,
        {"error": {"message": "Function call is missing a thought_signature", "status": "INVALID_ARGUMENT"}},
        None,
    )
    with pytest.raises(ProviderError, match="Gemini request rejected \\(HTTP 400") as exc_info:
        gp.generate([ChatMessage(role="user", content="Hi")])
    assert "thought_signature" in str(exc_info.value)
    assert "unavailable or invalid" not in str(exc_info.value)

    # 2. Actual invalid/nonexistent model (HTTP 404 or 400 model not found)
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        404,
        {"error": {"message": "models/nonexistent is not found", "status": "NOT_FOUND"}},
        None,
    )
    with pytest.raises(ProviderError, match="unavailable or invalid"):
        gp.generate([ChatMessage(role="user", content="Hi")])

    # 3. Permission denied (HTTP 403)
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        403,
        {"error": {"message": "Caller does not have permission", "status": "PERMISSION_DENIED"}},
        None,
    )
    with pytest.raises(ProviderError, match="Gemini permission denied \\(HTTP 403"):
        gp.generate([ChatMessage(role="user", content="Hi")])

    # 4. Authentication failed (HTTP 401)
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        401,
        {"error": {"message": "API key not valid", "status": "UNAUTHENTICATED"}},
        None,
    )
    with pytest.raises(ProviderError, match="Gemini authentication failed"):
        gp.generate([ChatMessage(role="user", content="Hi")])
