"""Unit tests for ZETRO cloud (OpenAI) and local (Ollama) providers."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import urllib.error

import pytest

from google.genai import errors as genai_errors

from providers.base_provider import ChatMessage, ProviderError
from providers.gemini_provider import GeminiProvider
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider


def test_openai_provider_success_with_mock() -> None:
    """Verify OpenAIProvider calls the Responses API and returns normalized output."""
    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="Hello from mocked OpenAI!"
    )

    provider = OpenAIProvider(
        api_key="sk-test-key",
        model="gpt-4o-mini",
        client=mock_client,
    )
    response = provider.generate([ChatMessage(role="user", content="Hi")])

    assert response.provider == "cloud"
    assert response.model == "gpt-4o-mini"
    assert response.content == "Hello from mocked OpenAI!"
    mock_client.responses.create.assert_called_once_with(
        model="gpt-4o-mini",
        input=[{"role": "user", "content": "Hi"}],
    )


def test_openai_provider_missing_api_key() -> None:
    """Verify OpenAIProvider raises ProviderError when API key is missing."""
    provider = OpenAIProvider(api_key=None, model="gpt-4o-mini")
    with pytest.raises(ProviderError, match="API key is missing"):
        provider.generate([ChatMessage(role="user", content="Hi")])


def test_ollama_provider_success_with_mock() -> None:
    """Verify OllamaProvider posts to /api/chat and parses the JSON reply."""
    fake_payload = json.dumps(
        {"message": {"role": "assistant", "content": "Hello from mocked Ollama!"}}
    ).encode("utf-8")

    fake_resp = MagicMock()
    fake_resp.read.return_value = fake_payload
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False

    provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.2")
    with patch("urllib.request.urlopen", return_value=fake_resp) as mock_open:
        response = provider.generate([ChatMessage(role="user", content="Hi")])

    assert response.provider == "local"
    assert response.model == "llama3.2"
    assert response.content == "Hello from mocked Ollama!"
    assert mock_open.called


def test_ollama_provider_unavailable_raises_clear_error() -> None:
    """Verify OllamaProvider handles connection errors gracefully."""
    provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.2")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        with pytest.raises(ProviderError, match="Could not connect to Ollama"):
            provider.generate([ChatMessage(role="user", content="Hi")])


def test_ollama_provider_http_error_raises_clear_error() -> None:
    """Verify OllamaProvider handles HTTP errors such as missing models."""
    provider = OllamaProvider(base_url="http://localhost:11434", model="missing-model")
    http_err = urllib.error.HTTPError(
        url="http://localhost:11434/api/chat",
        code=404,
        msg="Not Found",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b""),
    )
    with patch("urllib.request.urlopen", side_effect=http_err):
        with pytest.raises(ProviderError, match="HTTP 404"):
            provider.generate([ChatMessage(role="user", content="Hi")])


def test_gemini_provider_success_with_mock() -> None:
    """Verify GeminiProvider converts history and returns normalized output."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="Hello from mocked Gemini!"
    )

    provider = GeminiProvider(
        api_key="test-gemini-key",
        model="gemini-2.5-flash",
        client=mock_client,
    )
    response = provider.generate(
        [
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello!"),
            ChatMessage(role="user", content="How are you?"),
        ]
    )

    assert response.provider == "gemini"
    assert response.model == "gemini-2.5-flash"
    assert response.content == "Hello from mocked Gemini!"

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert [c.role for c in call_kwargs["contents"]] == ["user", "model", "user"]
    assert call_kwargs["config"].system_instruction == "Be concise."


def test_gemini_provider_missing_api_key() -> None:
    """Verify GeminiProvider raises ProviderError when GEMINI_API_KEY is missing."""
    provider = GeminiProvider(api_key=None, model="gemini-2.5-flash")
    with pytest.raises(ProviderError, match="Gemini API key is missing"):
        provider.generate([ChatMessage(role="user", content="Hi")])


def test_gemini_provider_missing_or_invalid_model() -> None:
    """Verify GeminiProvider handles empty model names and API 404 model errors."""
    empty_model_provider = GeminiProvider(api_key="test-key", model="")
    with pytest.raises(ProviderError, match="Gemini model is not configured"):
        empty_model_provider.generate([ChatMessage(role="user", content="Hi")])

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        404, {"error": {"message": "Model not found"}}, None
    )
    invalid_model_provider = GeminiProvider(
        api_key="test-key",
        model="gemini-nonexistent",
        client=mock_client,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(ProviderError, match="unavailable or invalid \\(HTTP 404\\)"):
        invalid_model_provider.generate([ChatMessage(role="user", content="Hi")])
    assert mock_client.models.generate_content.call_count == 1


def test_gemini_provider_network_or_api_error() -> None:
    """Verify GeminiProvider retries temporary connection errors up to 3 attempts."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = ConnectionError("Network down")
    delays: list[float] = []

    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=mock_client,
        sleep_fn=delays.append,
    )
    with pytest.raises(ProviderError, match="Network problem while contacting Gemini"):
        provider.generate([ChatMessage(role="user", content="Hi")])

    assert mock_client.models.generate_content.call_count == 3
    assert len(delays) == 2


def test_gemini_provider_retries_503_and_succeeds() -> None:
    """Verify GeminiProvider retries HTTP 503 and returns when a retry succeeds."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        genai_errors.APIError(503, {"error": {"message": "Service Unavailable"}}, None),
        genai_errors.APIError(503, {"error": {"message": "Service Unavailable"}}, None),
        SimpleNamespace(text="Recovered after 503!"),
    ]
    delays: list[float] = []

    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=mock_client,
        sleep_fn=delays.append,
    )
    response = provider.generate([ChatMessage(role="user", content="Hi")])

    assert response.content == "Recovered after 503!"
    assert mock_client.models.generate_content.call_count == 3
    assert len(delays) == 2
    assert delays[1] >= delays[0] * 0.5  # exponential backoff with jitter


def test_gemini_provider_exhausts_retries_on_503() -> None:
    """Verify GeminiProvider stops after 3 attempts on persistent HTTP 503."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        503, {"error": {"message": "Model overloaded"}}, None
    )
    delays: list[float] = []

    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=mock_client,
        sleep_fn=delays.append,
    )
    with pytest.raises(ProviderError, match="temporarily overloaded or unavailable \\(HTTP 503\\)"):
        provider.generate([ChatMessage(role="user", content="Hi")])

    assert mock_client.models.generate_content.call_count == 3
    assert len(delays) == 2


def test_gemini_provider_retries_429_rate_limit() -> None:
    """Verify GeminiProvider retries HTTP 429 and surfaces a clear message if exhausted."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        429, {"error": {"message": "Quota exceeded"}}, None
    )
    delays: list[float] = []

    provider = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=mock_client,
        sleep_fn=delays.append,
    )
    with pytest.raises(ProviderError, match="rate limit or quota exceeded \\(HTTP 429\\)"):
        provider.generate([ChatMessage(role="user", content="Hi")])

    assert mock_client.models.generate_content.call_count == 3
    assert len(delays) == 2


def test_gemini_provider_does_not_retry_permanent_auth_error() -> None:
    """Verify GeminiProvider does not retry permanent 401/403 authentication errors."""
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.APIError(
        401, {"error": {"message": "API key invalid"}}, None
    )
    delays: list[float] = []

    provider = GeminiProvider(
        api_key="bad-key",
        model="gemini-2.5-flash",
        client=mock_client,
        sleep_fn=delays.append,
    )
    with pytest.raises(ProviderError, match="authentication failed \\(HTTP 401\\)"):
        provider.generate([ChatMessage(role="user", content="Hi")])

    assert mock_client.models.generate_content.call_count == 1
    assert delays == []
