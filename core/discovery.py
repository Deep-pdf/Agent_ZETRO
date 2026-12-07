"""Automatic provider connectivity verification and Ollama model discovery."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any
import urllib.error
import urllib.request

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import groq
import openai

from config.settings import Settings


class ConnectionStatus:
    """Canonical provider connection status labels."""

    CONNECTED = "CONNECTED"
    NOT_CONFIGURED = "NOT CONFIGURED"
    KEY_SAVED = "KEY SAVED"
    DISCONNECTED = "DISCONNECTED"
    AUTHENTICATION_FAILED = "AUTHENTICATION FAILED"
    MODEL_NOT_INSTALLED = "MODEL NOT INSTALLED"
    MODEL_UNAVAILABLE = "MODEL UNAVAILABLE"
    NO_LOCAL_MODELS = "NO LOCAL MODELS"
    QUOTA_EXCEEDED = "QUOTA EXCEEDED"
    NETWORK_ERROR = "NETWORK ERROR"
    SECURE_STORAGE_ERROR = "SECURE STORAGE ERROR"
    CHECKING = "CHECKING"
    ERROR = "ERROR"


@dataclass(frozen=True)
class OllamaModelInfo:
    """Metadata for a locally installed Ollama model."""

    name: str
    size_bytes: int | None = None
    family: str | None = None
    parameter_size: str | None = None


@dataclass(frozen=True)
class ProviderStatus:
    """Verified connection state and model metadata for a single provider."""

    provider: str
    status: str
    model: str
    detail: str
    available_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class DiscoverySnapshot:
    """Aggregated provider verification and local model discovery results."""

    gemini: ProviderStatus
    openai: ProviderStatus
    ollama: ProviderStatus
    ollama_models: tuple[OllamaModelInfo, ...] = ()
    groq: ProviderStatus = field(
        default_factory=lambda: ProviderStatus(
            provider="groq",
            status=ConnectionStatus.NOT_CONFIGURED,
            model="",
            detail="Groq not yet checked.",
        )
    )


def discover_ollama(
    base_url: str,
    configured_model: str,
    timeout: float = 3.0,
) -> tuple[ProviderStatus, tuple[OllamaModelInfo, ...]]:
    """Query Ollama's `/api/tags` endpoint to discover installed local models."""
    cleaned_url = base_url.strip().rstrip("/")
    if not cleaned_url:
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.NOT_CONFIGURED,
                model="",
                detail="OLLAMA_BASE_URL is not configured.",
            ),
            (),
        )

    endpoint = f"{cleaned_url}/api/tags"
    request = urllib.request.Request(url=endpoint, method="GET")

    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            raw_data = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError):
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.DISCONNECTED,
                model=configured_model,
                detail=f"Ollama API unreachable at {cleaned_url}.",
            ),
            (),
        )
    except Exception as exc:
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.ERROR,
                model=configured_model,
                detail=f"Ollama discovery error ({type(exc).__name__}).",
            ),
            (),
        )

    try:
        parsed = json.loads(raw_data)
    except json.JSONDecodeError:
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.ERROR,
                model=configured_model,
                detail="Ollama returned invalid JSON from /api/tags.",
            ),
            (),
        )

    raw_models = parsed.get("models") if isinstance(parsed, dict) else None
    models: list[OllamaModelInfo] = []
    if isinstance(raw_models, list):
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            details = item.get("details") if isinstance(item.get("details"), dict) else {}
            size_val = item.get("size")
            models.append(
                OllamaModelInfo(
                    name=name,
                    size_bytes=int(size_val) if isinstance(size_val, int) else None,
                    family=str(details.get("family")) if details.get("family") else None,
                    parameter_size=str(details.get("parameter_size"))
                    if details.get("parameter_size")
                    else None,
                )
            )

    installed_names = tuple(m.name for m in models)
    if not installed_names:
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.NO_LOCAL_MODELS,
                model="",
                detail="No local Ollama models installed. Run: ollama pull <model>",
                available_models=(),
            ),
            (),
        )

    target = configured_model.strip()
    if target and target in installed_names:
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.CONNECTED,
                model=target,
                detail=f"{len(installed_names)} local model(s) installed.",
                available_models=installed_names,
            ),
            tuple(models),
        )

    if target:
        return (
            ProviderStatus(
                provider="ollama",
                status=ConnectionStatus.MODEL_NOT_INSTALLED,
                model=target,
                detail=f"Model '{target}' is not installed locally.",
                available_models=installed_names,
            ),
            tuple(models),
        )

    # No pre-configured model: select the first installed model.
    return (
        ProviderStatus(
            provider="ollama",
            status=ConnectionStatus.CONNECTED,
            model=installed_names[0],
            detail=f"{len(installed_names)} local model(s) installed.",
            available_models=installed_names,
        ),
        tuple(models),
    )


def verify_gemini(
    api_key: str | None,
    model: str,
    client: Any | None = None,
    probe_generation: bool = False,
) -> ProviderStatus:
    """Verify Gemini API key and model reachability with a lightweight metadata call."""
    cleaned_key = api_key.strip() if api_key else ""
    cleaned_model = model.strip()

    if not cleaned_key:
        return ProviderStatus(
            provider="gemini",
            status=ConnectionStatus.NOT_CONFIGURED,
            model=cleaned_model,
            detail="GEMINI_API_KEY is not configured.",
            available_models=(cleaned_model,) if cleaned_model else (),
        )
    if not cleaned_model:
        return ProviderStatus(
            provider="gemini",
            status=ConnectionStatus.NOT_CONFIGURED,
            model="",
            detail="GEMINI_MODEL is not configured.",
            available_models=(),
        )

    try:
        active_client = (
            client
            if client is not None
            else genai.Client(
                api_key=cleaned_key,
                http_options=genai_types.HttpOptions(
                    retry_options=genai_types.HttpRetryOptions(attempts=1)
                ),
            )
        )
        active_client.models.get(model=cleaned_model)
        if probe_generation:
            active_client.models.generate_content(
                model=cleaned_model,
                contents="Reply with OK",
                config=genai_types.GenerateContentConfig(max_output_tokens=16),
            )
        return ProviderStatus(
            provider="gemini",
            status=ConnectionStatus.CONNECTED,
            model=cleaned_model,
            detail="Gemini API verified.",
            available_models=(cleaned_model,),
        )
    except genai_errors.APIError as exc:
        code = getattr(exc, "code", None)
        raw_msg = str(getattr(exc, "message", None) or str(exc) or "").strip()
        low_msg = raw_msg.lower()
        if code in (401, 403) or "api_key" in low_msg or "api key" in low_msg:
            status = ConnectionStatus.AUTHENTICATION_FAILED
            detail = f"Gemini authentication failed (HTTP {code or 401})."
        elif code == 404:
            status = ConnectionStatus.MODEL_UNAVAILABLE
            detail = f"Gemini model '{cleaned_model}' is unavailable or not found (HTTP 404)."
        elif code == 429:
            status = ConnectionStatus.QUOTA_EXCEEDED
            detail = "Gemini quota or rate limit exceeded (HTTP 429)."
        elif code in (500, 502, 503, 504):
            status = ConnectionStatus.DISCONNECTED
            detail = f"Gemini service temporarily unavailable (HTTP {code})."
        else:
            status = ConnectionStatus.ERROR
            detail = f"Gemini validation error (HTTP {code or 'unknown'})."
        return ProviderStatus(
            provider="gemini",
            status=status,
            model=cleaned_model,
            detail=detail,
            available_models=(cleaned_model,),
        )
    except (TimeoutError, ConnectionError, OSError):
        return ProviderStatus(
            provider="gemini",
            status=ConnectionStatus.DISCONNECTED,
            model=cleaned_model,
            detail="Network error contacting Gemini API.",
            available_models=(cleaned_model,),
        )
    except Exception as exc:
        return ProviderStatus(
            provider="gemini",
            status=ConnectionStatus.ERROR,
            model=cleaned_model,
            detail=f"Unexpected Gemini verification error ({type(exc).__name__}).",
            available_models=(cleaned_model,),
        )


def verify_openai(
    api_key: str | None,
    model: str,
    client: Any | None = None,
    timeout: float = 8.0,
    probe_generation: bool = True,
) -> ProviderStatus:
    """Verify OpenAI API key, model availability, and minimal live response."""
    cleaned_key = api_key.strip() if api_key else ""
    cleaned_model = model.strip()

    if not cleaned_key:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.NOT_CONFIGURED,
            model=cleaned_model,
            detail="OPENAI_API_KEY is not configured.",
            available_models=(cleaned_model,) if cleaned_model else (),
        )
    if not cleaned_model:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.NOT_CONFIGURED,
            model="",
            detail="OPENAI_MODEL is not configured.",
            available_models=(),
        )

    try:
        active_client = (
            client
            if client is not None
            else openai.OpenAI(api_key=cleaned_key, timeout=timeout, max_retries=0)
        )
        active_client.models.retrieve(cleaned_model)
        if probe_generation:
            active_client.responses.create(
                model=cleaned_model,
                input="Reply with OK",
                max_output_tokens=16,
            )
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.CONNECTED,
            model=cleaned_model,
            detail="OpenAI API verified (minimal request succeeded).",
            available_models=(cleaned_model,),
        )
    except openai.AuthenticationError:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.AUTHENTICATION_FAILED,
            model=cleaned_model,
            detail="OpenAI authentication failed (invalid API key).",
            available_models=(cleaned_model,),
        )
    except openai.PermissionDeniedError as exc:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.AUTHENTICATION_FAILED,
            model=cleaned_model,
            detail=f"OpenAI permission denied ({getattr(exc, 'message', '') or 'check permissions'}).",
            available_models=(cleaned_model,),
        )
    except openai.RateLimitError:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.QUOTA_EXCEEDED,
            model=cleaned_model,
            detail="OpenAI quota or rate limit exceeded.",
            available_models=(cleaned_model,),
        )
    except (openai.APIConnectionError, openai.APITimeoutError, TimeoutError, ConnectionError, OSError):
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.DISCONNECTED,
            model=cleaned_model,
            detail="Network error contacting OpenAI API.",
            available_models=(cleaned_model,),
        )
    except openai.NotFoundError:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.ERROR,
            model=cleaned_model,
            detail=f"OpenAI model '{cleaned_model}' not found.",
            available_models=(cleaned_model,),
        )
    except openai.BadRequestError as exc:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.ERROR,
            model=cleaned_model,
            detail=f"OpenAI rejected verification request ({getattr(exc, 'message', '') or 'HTTP 400'}).",
            available_models=(cleaned_model,),
        )
    except Exception as exc:
        return ProviderStatus(
            provider="openai",
            status=ConnectionStatus.ERROR,
            model=cleaned_model,
            detail=f"OpenAI verification error ({type(exc).__name__}).",
            available_models=(cleaned_model,),
        )


def verify_groq(
    api_key: str | None,
    model: str,
    client: Any | None = None,
    timeout: float = 8.0,
    probe_generation: bool = True,
) -> ProviderStatus:
    """Verify Groq API key, list models, and run a minimal completion check."""
    cleaned_key = api_key.strip() if api_key else ""
    cleaned_model = model.strip()

    if not cleaned_key:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.NOT_CONFIGURED,
            model=cleaned_model,
            detail="Groq API key is not configured.",
            available_models=(cleaned_model,) if cleaned_model else (),
        )
    if not cleaned_model:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.NOT_CONFIGURED,
            model="",
            detail="Groq model is not configured.",
            available_models=(),
        )

    try:
        active_client = (
            client
            if client is not None
            else groq.Groq(api_key=cleaned_key, timeout=timeout, max_retries=0)
        )
        models_resp = active_client.models.list()
        items = getattr(models_resp, "data", None) or []
        discovered = tuple(
            sorted(
                str(getattr(m, "id", "")).strip()
                for m in items
                if str(getattr(m, "id", "")).strip()
                and "whisper" not in str(getattr(m, "id", "")).lower()
            )
        )
        if discovered and cleaned_model not in discovered:
            return ProviderStatus(
                provider="groq",
                status=ConnectionStatus.MODEL_UNAVAILABLE,
                model=cleaned_model,
                detail=f"Groq model '{cleaned_model}' is unavailable in your account.",
                available_models=discovered,
            )
        if probe_generation:
            active_client.chat.completions.create(
                model=cleaned_model,
                messages=[{"role": "user", "content": "Reply with OK"}],
                max_tokens=8,
            )
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.CONNECTED,
            model=cleaned_model,
            detail="Groq API verified (minimal request succeeded).",
            available_models=discovered or (cleaned_model,),
        )
    except groq.AuthenticationError:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.AUTHENTICATION_FAILED,
            model=cleaned_model,
            detail="Groq authentication failed (invalid API key).",
            available_models=(cleaned_model,),
        )
    except groq.PermissionDeniedError:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.AUTHENTICATION_FAILED,
            model=cleaned_model,
            detail="Groq permission denied for this API key.",
            available_models=(cleaned_model,),
        )
    except groq.RateLimitError:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.QUOTA_EXCEEDED,
            model=cleaned_model,
            detail="Groq rate limit or quota exceeded.",
            available_models=(cleaned_model,),
        )
    except groq.NotFoundError:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.MODEL_UNAVAILABLE,
            model=cleaned_model,
            detail=f"Groq model '{cleaned_model}' is unavailable or not found.",
            available_models=(cleaned_model,),
        )
    except (groq.APIConnectionError, groq.APITimeoutError, TimeoutError, ConnectionError, OSError):
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.NETWORK_ERROR,
            model=cleaned_model,
            detail="Network error contacting Groq API.",
            available_models=(cleaned_model,),
        )
    except Exception as exc:
        return ProviderStatus(
            provider="groq",
            status=ConnectionStatus.ERROR,
            model=cleaned_model,
            detail=f"Groq verification error ({type(exc).__name__}).",
            available_models=(cleaned_model,),
        )


def run_full_discovery(settings: Settings) -> DiscoverySnapshot:
    """Verify all providers and discover locally installed Ollama models."""
    gemini_status = verify_gemini(settings.gemini_api_key, settings.gemini_model)
    openai_status = verify_openai(settings.openai_api_key, settings.openai_model)
    groq_status = verify_groq(settings.groq_api_key, settings.groq_model)
    ollama_status, ollama_models = discover_ollama(
        settings.ollama_base_url,
        settings.ollama_model,
    )
    return DiscoverySnapshot(
        gemini=gemini_status,
        openai=openai_status,
        groq=groq_status,
        ollama=ollama_status,
        ollama_models=ollama_models,
    )
