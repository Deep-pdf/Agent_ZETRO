"""Unit tests for ZETRO cloud (OpenAI) and local (Ollama) providers."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import urllib.error

import pytest

from providers.base_provider import ChatMessage, ProviderError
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
