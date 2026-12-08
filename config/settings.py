"""Application settings for ZETRO.

Loads configuration from environment variables and an optional `.env` file
located at the project root. Secrets such as API keys are never hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
VALID_PROVIDERS: frozenset[str] = frozenset(
    {"auto", "gemini", "openai", "groq", "ollama", "cloud", "local"}
)


def _parse_allowed_dirs(raw_value: str | None, default_dir: Path) -> tuple[Path, ...]:
    """Parse a comma-separated list of allowed directories into resolved Paths."""
    if not raw_value or not raw_value.strip():
        return (default_dir.resolve(),)
    paths: list[Path] = []
    for item in raw_value.split(","):
        cleaned = item.strip()
        if cleaned:
            paths.append(Path(cleaned).expanduser().resolve())
    return tuple(paths) if paths else (default_dir.resolve(),)


@dataclass(frozen=True)
class TaskSettings:
    """Persistent configuration for ZETRO's autonomous TaskPlanner & ExecutionEngine."""

    autonomous_planning_enabled: bool = True
    max_steps: int = 12
    max_recovery_attempts: int = 3
    max_execution_duration_s: int = 300
    require_bulk_approval: bool = True
    allow_safe_retries: bool = True
    resume_interrupted_tasks: bool = True
    prefer_local_planning: bool = True
    task_log_level: str = "INFO"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime configuration for ZETRO."""

    app_name: str = "ZETRO"
    environment: str = "development"
    log_level: str = "INFO"
    provider: str = "ollama"
    base_dir: Path = BASE_DIR
    log_dir: Path = BASE_DIR / "logs"
    db_path: Path = BASE_DIR / "memory" / "zetro_memory.sqlite3"
    allowed_dirs: tuple[Path, ...] = field(default_factory=lambda: (BASE_DIR,))

    # Cloud AI provider (OpenAI)
    openai_api_key: str | None = field(default=None, repr=False)
    openai_model: str = "gpt-4o-mini"

    # Cloud AI provider (Google Gemini)
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = ""

    # Cloud AI provider (Groq)
    groq_api_key: str | None = field(default=None, repr=False)
    groq_model: str = "llama-3.3-70b-versatile"

    # Local AI provider (Ollama)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Safety & cost controls
    require_confirmation: bool = True
    free_mode_only: bool = False
    disabled_providers: tuple[str, ...] = ()

    @property
    def has_openai_key(self) -> bool:
        """Return True if a non-empty OpenAI API key is configured."""
        return bool(self.openai_api_key and self.openai_api_key.strip())

    @property
    def has_gemini_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def has_groq_key(self) -> bool:
        """Return True if a non-empty Groq API key is configured."""
        return bool(self.groq_api_key and self.groq_api_key.strip())

    def validate(self) -> list[str]:
        """Validate configuration values and return a list of error messages."""
        errors: list[str] = []
        if self.log_level.upper() not in VALID_LOG_LEVELS:
            errors.append(
                f"Invalid ZETRO_LOG_LEVEL '{self.log_level}'. "
                f"Expected one of: {', '.join(sorted(VALID_LOG_LEVELS))}."
            )
        if self.provider.lower() not in VALID_PROVIDERS:
            errors.append(
                f"Invalid ZETRO_PROVIDER '{self.provider}'. "
                f"Expected one of: {', '.join(sorted(VALID_PROVIDERS))}."
            )
        if not self.base_dir.exists():
            errors.append(f"Base directory does not exist: {self.base_dir}")
        if not self.ollama_base_url.startswith(("http://", "https://")):
            errors.append(
                f"Invalid OLLAMA_BASE_URL '{self.ollama_base_url}'. "
                "Must start with http:// or https://."
            )
        return errors


def get_settings(env_file: Path | None = None, use_keyring: bool = True) -> Settings:
    """Load environment variables and OS credentials into a configured Settings instance.

    Args:
        env_file: Optional path to a `.env` file. Defaults to `<BASE_DIR>/.env`.
        use_keyring: When True, OS keyring credentials take priority over `.env`.
    """
    target_env = env_file if env_file is not None else BASE_DIR / ".env"
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    log_dir_raw = os.getenv("ZETRO_LOG_DIR")
    db_path_raw = os.getenv("ZETRO_DB_PATH")
    require_confirm_raw = os.getenv("ZETRO_REQUIRE_CONFIRMATION", "true").strip().lower()
    free_mode_raw = os.getenv("ZETRO_FREE_MODE_ONLY", "false").strip().lower()

    def _resolve_key(provider_id: str, env_var: str) -> str | None:
        env_val = os.getenv(env_var) or None
        if not use_keyring:
            return env_val
        try:
            from security.credential_manager import CredentialManager, SecureStorageError

            return CredentialManager().get_credential(provider_id, env_fallback=env_val)
        except SecureStorageError:
            return env_val

    return Settings(
        app_name=os.getenv("ZETRO_APP_NAME", "ZETRO").strip() or "ZETRO",
        environment=os.getenv("ZETRO_ENV", "development").strip() or "development",
        log_level=os.getenv("ZETRO_LOG_LEVEL", "INFO").strip().upper() or "INFO",
        provider=os.getenv("ZETRO_PROVIDER", "ollama").strip().lower() or "ollama",
        base_dir=BASE_DIR,
        log_dir=Path(log_dir_raw).expanduser().resolve() if log_dir_raw else BASE_DIR / "logs",
        db_path=Path(db_path_raw).expanduser().resolve()
        if db_path_raw
        else BASE_DIR / "memory" / "zetro_memory.sqlite3",
        allowed_dirs=_parse_allowed_dirs(os.getenv("ZETRO_ALLOWED_DIRS"), BASE_DIR),
        openai_api_key=_resolve_key("openai", "OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        gemini_api_key=_resolve_key("gemini", "GEMINI_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "").strip(),
        groq_api_key=_resolve_key("groq", "GROQ_API_KEY"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
        or "llama-3.3-70b-versatile",
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        or "http://localhost:11434",
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2").strip() or "llama3.2",
        require_confirmation=require_confirm_raw not in {"false", "0", "no"},
        free_mode_only=free_mode_raw in {"true", "1", "yes"},
    )
