"""OS-backed secure credential management for ZETRO using `keyring`.

On Windows, credentials are stored in Windows Credential Manager (`WinVaultKeyring`).
Plaintext fallback is intentionally prohibited: if the OS secure backend is
unavailable, ZETRO refuses to save credentials and raises SecureStorageError.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import keyring
from keyring.errors import KeyringError, PasswordDeleteError

SERVICE_NAME = "ZETRO_AI_AGENT"

SUPPORTED_CREDENTIAL_PROVIDERS: tuple[str, ...] = (
    "gemini",
    "openai",
    "groq",
    "openrouter",
    "deepseek",
    "glm",
    "cohere",
)

_PLACEHOLDER_MARKERS: tuple[str, ...] = (
    "your_api_key",
    "your-api-key",
    "replace_me",
    "placeholder",
    "changeme",
    "xxxx",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"gsk_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{12,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{10,}", re.IGNORECASE),
)


class SecureStorageError(RuntimeError):
    """Raised when the OS secure credential backend is unavailable or fails."""


class CredentialValidationError(ValueError):
    """Raised when a user-supplied API key fails basic format validation."""


def redact_secrets(text: str) -> str:
    """Redact common API key and Bearer token patterns from strings."""
    cleaned = text or ""
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("***REDACTED***", cleaned)
    return cleaned


def _normalize_provider(provider: str) -> str:
    cleaned = (provider or "").strip().lower()
    if cleaned not in SUPPORTED_CREDENTIAL_PROVIDERS:
        raise CredentialValidationError(
            f"Unsupported credential provider '{provider}'. "
            f"Supported: {', '.join(SUPPORTED_CREDENTIAL_PROVIDERS)}."
        )
    return cleaned


def _ensure_secure_backend(kr: Any | None = None) -> Any:
    """Verify an active, non-plaintext OS keyring backend is available."""
    try:
        backend = kr if kr is not None else keyring.get_keyring()
    except Exception as exc:
        raise SecureStorageError(
            f"OS secure credential store unavailable ({type(exc).__name__}). "
            "Refusing plaintext fallback."
        ) from exc

    mod_name = type(backend).__module__.lower()
    cls_name = type(backend).__name__.lower()
    if "fail" in mod_name or "null" in mod_name or "plaintext" in mod_name or "plaintext" in cls_name:
        raise SecureStorageError(
            f"No secure OS credential backend available (detected '{type(backend).__name__}'). "
            "Refusing to store API keys in plaintext."
        )
    return backend


class CredentialManager:
    """Centralized, secret-safe credential manager backed by OS keyring."""

    def __init__(self, service_name: str = SERVICE_NAME, backend: Any | None = None) -> None:
        self._service = service_name
        self._backend = backend
        self._logger = logging.getLogger("zetro.security.credentials")

    def backend_name(self) -> str:
        """Return the active secure backend class name."""
        backend = _ensure_secure_backend(self._backend)
        return f"{type(backend).__module__}.{type(backend).__name__}"

    @staticmethod
    def validate_credential_format(provider: str, api_key: str) -> str:
        """Validate provider identifier and basic API key format without logging the key."""
        prov = _normalize_provider(provider)
        key = (api_key or "").strip()
        if not key:
            raise CredentialValidationError("API key cannot be empty.")
        if any(ch.isspace() for ch in key):
            raise CredentialValidationError("API key must not contain spaces or newlines.")
        if len(key) < 12:
            raise CredentialValidationError("API key is too short to be valid.")
        low = key.lower()
        if any(marker in low for marker in _PLACEHOLDER_MARKERS):
            raise CredentialValidationError("Placeholder text is not a valid API key.")

        if prov == "groq" and not key.startswith("gsk_"):
            raise CredentialValidationError("Groq API keys must start with 'gsk_'.")
        if prov == "openai" and not key.startswith("sk-"):
            raise CredentialValidationError("OpenAI API keys must start with 'sk-'.")
        if prov == "gemini" and not key.startswith("AIza"):
            raise CredentialValidationError("Gemini API keys typically start with 'AIza'.")
        return key

    def save_credential(self, provider: str, api_key: str) -> None:
        """Validate and save `api_key` into the OS secure credential store."""
        prov = _normalize_provider(provider)
        validated = self.validate_credential_format(prov, api_key)
        backend = _ensure_secure_backend(self._backend)
        try:
            backend.set_password(self._service, f"{prov}_api_key", validated)
            self._logger.info("Saved credential for provider '%s' in OS credential store.", prov)
        except KeyringError as exc:
            raise SecureStorageError(
                f"Failed to save credential for '{prov}' in OS credential store ({type(exc).__name__})."
            ) from exc
        except Exception as exc:
            raise SecureStorageError(
                f"Secure credential backend error while saving '{prov}' ({type(exc).__name__})."
            ) from exc

    def get_credential(self, provider: str, env_fallback: str | None = None) -> str | None:
        """Retrieve credential from OS store first, falling back to legacy `.env` if unset."""
        prov = _normalize_provider(provider)
        try:
            backend = _ensure_secure_backend(self._backend)
            stored = backend.get_password(self._service, f"{prov}_api_key")
            if stored and stored.strip():
                return stored.strip()
        except SecureStorageError:
            raise
        except Exception as exc:
            raise SecureStorageError(
                f"Secure credential backend error while reading '{prov}' ({type(exc).__name__})."
            ) from exc

        if env_fallback and env_fallback.strip():
            return env_fallback.strip()
        return None

    def delete_credential(self, provider: str) -> bool:
        """Delete stored credential for `provider` from the OS credential store."""
        prov = _normalize_provider(provider)
        backend = _ensure_secure_backend(self._backend)
        try:
            backend.delete_password(self._service, f"{prov}_api_key")
            self._logger.info("Deleted credential for provider '%s' from OS credential store.", prov)
            return True
        except PasswordDeleteError:
            return False
        except KeyringError as exc:
            raise SecureStorageError(
                f"Failed to delete credential for '{prov}' ({type(exc).__name__})."
            ) from exc
        except Exception as exc:
            raise SecureStorageError(
                f"Secure credential backend error while deleting '{prov}' ({type(exc).__name__})."
            ) from exc

    def has_credential(self, provider: str, env_fallback: str | None = None) -> bool:
        """Return True if a credential exists in OS store or legacy env fallback."""
        return self.get_credential(provider, env_fallback=env_fallback) is not None

    def credential_source(self, provider: str, env_fallback: str | None = None) -> str:
        """Return 'keyring', 'env', or 'none' without exposing any secret value."""
        prov = _normalize_provider(provider)
        backend = _ensure_secure_backend(self._backend)
        try:
            stored = backend.get_password(self._service, f"{prov}_api_key")
            if stored and stored.strip():
                return "keyring"
        except Exception as exc:
            raise SecureStorageError(
                f"Secure credential backend unavailable ({type(exc).__name__})."
            ) from exc
        if env_fallback and env_fallback.strip():
            return "env"
        return "none"
