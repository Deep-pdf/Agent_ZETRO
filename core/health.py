"""Offline health check for the ZETRO project foundation.

Verifies Python version, required project directories, and configuration
validity without making any external network or AI API calls.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys

from config.settings import Settings, get_settings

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


def run_health_check(settings: Settings | None = None) -> HealthReport:
    """Run all offline foundation checks and return a HealthReport."""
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

    # 4. Environment file & provider readiness (informational, offline)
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

    openai_status = (
        f"Configured (model: {active_settings.openai_model})"
        if active_settings.has_openai_key
        else "Not configured (optional until OpenAI is used)"
    )
    checks.append(
        HealthCheckItem(
            name="OpenAI Config",
            passed=True,
            message=openai_status,
        )
    )

    gemini_model_label = active_settings.gemini_model or "not set"
    gemini_status = (
        f"Configured (model: {gemini_model_label})"
        if active_settings.has_gemini_key
        else f"Not configured (optional until Gemini is used; model: {gemini_model_label})"
    )
    checks.append(
        HealthCheckItem(
            name="Gemini Config",
            passed=True,
            message=gemini_status,
        )
    )

    checks.append(
        HealthCheckItem(
            name="Ollama Config",
            passed=True,
            message=f"Endpoint: {active_settings.ollama_base_url} (model: {active_settings.ollama_model})",
        )
    )

    checks.append(
        HealthCheckItem(
            name="Active Provider",
            passed=active_settings.provider.lower()
            in {"auto", "gemini", "openai", "ollama", "cloud", "local"},
            message=f"Selected mode: {active_settings.provider}",
        )
    )

    return HealthReport(checks=tuple(checks))
