"""Startup and configuration health check for ZETRO.

Verifies Python version, required project directories, configuration validity,
registered provider readiness (OpenAI, Gemini, Groq, Ollama), and optional
live connectivity without printing or exposing secret credentials.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys

from config.settings import Settings, get_settings
from core.discovery import (
    ConnectionStatus,
    ProviderStatus,
    discover_ollama,
    verify_gemini,
    verify_groq,
    verify_openai,
)
from core.router import AIRouter, PROVIDER_ALIASES

REQUIRED_DIRECTORIES: tuple[str, ...] = (
    "config",
    "core",
    "providers",
    "tools",
    "memory",
    "security",
    "interface",
    "tests",
    "logs",
    "docs",
)


class HealthStatus:
    """Explicit health status stages distinguishing configuration from connectivity."""

    CONFIGURED = "CONFIGURED"
    CREDENTIAL_AVAILABLE = "CREDENTIAL AVAILABLE"
    MODEL_SELECTED = "MODEL SELECTED"
    MODEL_AVAILABLE = "MODEL AVAILABLE"
    CONNECTED = "CONNECTED"
    ACTIVE = "ACTIVE"
    ERROR = "ERROR"


@dataclass(frozen=True)
class HealthCheckItem:
    """Result of a single health check item."""

    name: str
    passed: bool
    message: str


@dataclass(frozen=True)
class HealthReport:
    """Aggregated health check report for ZETRO."""

    checks: tuple[HealthCheckItem, ...]

    @property
    def is_healthy(self) -> bool:
        """Return True if all required checks passed."""
        return all(item.passed for item in self.checks)

    def format_report(self) -> str:
        """Return a human-readable multi-line summary of the health check."""
        lines: list[str] = ["ZETRO Health Check Report", "-" * 40]
        for item in self.checks:
            status = "PASS" if item.passed else "FAIL"
            lines.append(f"[{status}] {item.name}: {item.message}")
        lines.append("-" * 40)
        overall = "HEALTHY" if self.is_healthy else "UNHEALTHY"
        lines.append(f"Overall Status: {overall}")
        return "\n".join(lines)


def _provider_display_name(provider_id: str) -> str:
    return {
        "openai": "OpenAI",
        "gemini": "Gemini",
        "groq": "Groq",
        "ollama": "Ollama",
    }.get(provider_id, provider_id.capitalize())


def _provider_config_summary(provider_id: str, settings: Settings) -> tuple[bool, bool, str, str]:
    """Return (configured, has_credential, model_name, summary_message) for a provider."""
    if provider_id == "openai":
        has_cred = settings.has_openai_key
        model = settings.openai_model.strip()
        msg = (
            f"{HealthStatus.CONFIGURED} | {HealthStatus.CREDENTIAL_AVAILABLE} | {HealthStatus.MODEL_SELECTED} (model: {model or 'not set'})"
            if has_cred and model
            else (
                f"Model not selected (credential present)"
                if has_cred
                else "Not configured (optional until OpenAI is used)"
            )
        )
        return (has_cred and bool(model), has_cred, model, msg)

    if provider_id == "gemini":
        has_cred = settings.has_gemini_key
        model = settings.gemini_model.strip()
        msg = (
            f"{HealthStatus.CONFIGURED} | {HealthStatus.CREDENTIAL_AVAILABLE} | {HealthStatus.MODEL_SELECTED} (model: {model or 'not set'})"
            if has_cred and model
            else (
                f"Model not selected (credential present)"
                if has_cred
                else f"Not configured (optional until Gemini is used; model: {model or 'not set'})"
            )
        )
        return (has_cred and bool(model), has_cred, model, msg)

    if provider_id == "groq":
        has_cred = settings.has_groq_key
        model = settings.groq_model.strip()
        msg = (
            f"{HealthStatus.CONFIGURED} | {HealthStatus.CREDENTIAL_AVAILABLE} | {HealthStatus.MODEL_SELECTED} (model: {model or 'not set'})"
            if has_cred and model
            else (
                f"Model not selected (credential present)"
                if has_cred
                else f"Not configured (optional until Groq is used; model: {model or 'not set'})"
            )
        )
        return (has_cred and bool(model), has_cred, model, msg)

    if provider_id == "ollama":
        model = settings.ollama_model.strip()
        msg = (
            f"{HealthStatus.CONFIGURED} | {HealthStatus.MODEL_SELECTED} | Endpoint: {settings.ollama_base_url} (model: {model or 'not set'})"
        )
        return (bool(model), True, model, msg)

    return (False, False, "", "Unknown provider")


def _verify_provider_connectivity(
    provider_id: str,
    settings: Settings,
    *,
    probe_generation: bool = False,
) -> ProviderStatus:
    """Run live connectivity check for a registered provider."""
    if provider_id == "groq":
        return verify_groq(
            settings.groq_api_key,
            settings.groq_model,
            probe_generation=probe_generation,
        )
    if provider_id == "gemini":
        return verify_gemini(
            settings.gemini_api_key,
            settings.gemini_model,
            probe_generation=probe_generation,
        )
    if provider_id == "openai":
        return verify_openai(
            settings.openai_api_key,
            settings.openai_model,
            probe_generation=probe_generation,
        )
    if provider_id == "ollama":
        status_obj, _models = discover_ollama(
            settings.ollama_base_url,
            settings.ollama_model,
        )
        return status_obj
    return ProviderStatus(
        provider=provider_id,
        status=ConnectionStatus.ERROR,
        model="",
        detail=f"Provider '{provider_id}' is not registered.",
    )


def _check_active_provider(
    settings: Settings,
    registered_providers: set[str],
    *,
    verify_connectivity: bool,
    probe_generation: bool,
) -> HealthCheckItem:
    """Validate the currently selected active provider configuration and optional connectivity."""
    raw_mode = settings.provider.strip().lower()
    if raw_mode == "auto":
        ready_names = [
            _provider_display_name(pid)
            for pid in ("ollama", "groq", "gemini", "openai")
            if pid in registered_providers and _provider_config_summary(pid, settings)[0]
        ]
        if not ready_names:
            return HealthCheckItem(
                name="Active Provider",
                passed=False,
                message=f"{HealthStatus.ERROR}: AUTO mode selected, but no registered provider is configured.",
            )
        return HealthCheckItem(
            name="Active Provider",
            passed=True,
            message=f"{HealthStatus.ACTIVE}: auto (ready: {', '.join(ready_names)})",
        )

    canonical = PROVIDER_ALIASES.get(raw_mode, raw_mode)
    label = _provider_display_name(canonical)
    if canonical not in registered_providers:
        return HealthCheckItem(
            name=label,
            passed=False,
            message=f"{HealthStatus.ERROR}: Provider not registered (selected: '{settings.provider}')",
        )

    configured, has_cred, model, _ = _provider_config_summary(canonical, settings)
    if not has_cred:
        return HealthCheckItem(
            name=label,
            passed=False,
            message="API credential unavailable",
        )
    if not model:
        return HealthCheckItem(
            name=label,
            passed=False,
            message="Selected model unavailable (no model configured)",
        )

    if not verify_connectivity:
        return HealthCheckItem(
            name=label,
            passed=True,
            message=(
                f"{HealthStatus.CONFIGURED} | {HealthStatus.CREDENTIAL_AVAILABLE} | "
                f"{HealthStatus.MODEL_SELECTED} | {HealthStatus.ACTIVE} (model: {model})"
            ),
        )

    status_obj = _verify_provider_connectivity(
        canonical,
        settings,
        probe_generation=probe_generation,
    )
    if status_obj.status == ConnectionStatus.CONNECTED:
        return HealthCheckItem(
            name=label,
            passed=True,
            message=(
                f"{HealthStatus.CONFIGURED} | {HealthStatus.CREDENTIAL_AVAILABLE} | "
                f"{HealthStatus.MODEL_SELECTED} | {HealthStatus.MODEL_AVAILABLE} | "
                f"{HealthStatus.CONNECTED} | {HealthStatus.ACTIVE} (model: {model})"
            ),
        )
    if status_obj.status in (ConnectionStatus.MODEL_UNAVAILABLE, ConnectionStatus.MODEL_NOT_INSTALLED):
        return HealthCheckItem(
            name=label,
            passed=False,
            message=f"Selected model unavailable ({status_obj.detail})",
        )
    if status_obj.status == ConnectionStatus.NOT_CONFIGURED:
        return HealthCheckItem(
            name=label,
            passed=False,
            message=f"API credential unavailable ({status_obj.detail})",
        )
    return HealthCheckItem(
        name=label,
        passed=False,
        message=f"Connection test failed ({status_obj.status}: {status_obj.detail})",
    )


def run_health_check(
    settings: Settings | None = None,
    *,
    verify_connectivity: bool = False,
    probe_generation: bool = False,
) -> HealthReport:
    """Run foundation and provider health checks and return a HealthReport."""
    active_settings = settings if settings is not None else get_settings()
    checks: list[HealthCheckItem] = []

    # 1. Python version check
    py_version = sys.version_info
    py_ok = (py_version.major, py_version.minor) >= (3, 10)
    checks.append(
        HealthCheckItem(
            name="Python Version",
            passed=py_ok,
            message=f"{py_version.major}.{py_version.minor}.{py_version.micro} "
            f"({'supported' if py_ok else 'requires 3.10+'})",
        )
    )

    # 2. Required directories check
    missing_dirs = [
        d for d in REQUIRED_DIRECTORIES if not (active_settings.base_dir / d).is_dir()
    ]
    checks.append(
        HealthCheckItem(
            name="Project Directories",
            passed=len(missing_dirs) == 0,
            message="All required directories present"
            if not missing_dirs
            else f"Missing directories: {', '.join(missing_dirs)}",
        )
    )

    # 3. Settings validation
    validation_errors = active_settings.validate()
    checks.append(
        HealthCheckItem(
            name="Configuration Validation",
            passed=len(validation_errors) == 0,
            message="Settings valid"
            if not validation_errors
            else "; ".join(validation_errors),
        )
    )

    # 4. Environment file & provider readiness (informational; unconfigured optional providers never fail startup)
    env_exists = (active_settings.base_dir / ".env").is_file()
    checks.append(
        HealthCheckItem(
            name="Environment File (.env)",
            passed=True,
            message="Found .env file"
            if env_exists
            else "No .env file found (using default settings; copy .env.example to .env when ready)",
        )
    )

    try:
        router = AIRouter(active_settings)
        registered_providers = set(router._providers.keys())
    except Exception:
        registered_providers = {"gemini", "openai", "groq", "ollama"}

    for pid in ("openai", "gemini", "groq", "ollama"):
        if pid not in registered_providers:
            continue
        _, _, _, msg = _provider_config_summary(pid, active_settings)
        checks.append(
            HealthCheckItem(
                name=f"{_provider_display_name(pid)} Config",
                passed=True,
                message=msg,
            )
        )

    # 5. Active provider validation & optional live connectivity check
    checks.append(
        _check_active_provider(
            active_settings,
            registered_providers,
            verify_connectivity=verify_connectivity,
            probe_generation=probe_generation,
        )
    )

    return HealthReport(checks=tuple(checks))
