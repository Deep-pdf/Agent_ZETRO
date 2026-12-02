"""Basic unit tests for the ZETRO project foundation."""

from __future__ import annotations

import importlib
from pathlib import Path

from config.logging_config import setup_logging
from config.settings import BASE_DIR, Settings, get_settings
from core.health import run_health_check
from main import main


def test_package_imports() -> None:
    """Verify all top-level ZETRO packages can be imported cleanly."""
    packages = (
        "config",
        "core",
        "providers",
        "tools",
        "memory",
        "security",
        "interface",
        "tests",
    )
    for pkg in packages:
        module = importlib.import_module(pkg)
        assert module is not None


def test_default_settings_are_valid(tmp_path: Path) -> None:
    """Verify default settings load and pass validation without a .env file."""
    missing_env = tmp_path / "nonexistent.env"
    settings = get_settings(env_file=missing_env)

    assert settings.app_name == "ZETRO"
    assert settings.base_dir == BASE_DIR
    assert settings.validate() == []
    assert settings.require_confirmation is True


def test_invalid_settings_report_errors() -> None:
    """Verify invalid log level or Ollama URL is caught by Settings.validate()."""
    bad_settings = Settings(
        log_level="NOT_A_LEVEL",
        ollama_base_url="localhost:11434",
    )
    errors = bad_settings.validate()
    assert len(errors) == 2


def test_logging_setup_creates_log_file(tmp_path: Path) -> None:
    """Verify setup_logging writes log messages to the configured directory."""
    logger = setup_logging(log_level="INFO", log_dir=tmp_path, log_filename="test.log")
    logger.info("Foundation test log entry")

    # Flush and close handlers before reading on Windows
    root_logger = logger.parent
    if root_logger:
        for handler in list(root_logger.handlers):
            handler.flush()
            root_logger.removeHandler(handler)
            handler.close()

    log_file = tmp_path / "test.log"
    assert log_file.is_file()
    assert "Foundation test log entry" in log_file.read_text(encoding="utf-8")


def test_health_check_passes_offline() -> None:
    """Verify the offline health check succeeds on the initial project structure."""
    settings = get_settings()
    report = run_health_check(settings)

    assert report.is_healthy is True
    assert len(report.checks) >= 4


def test_main_health_check_exit_code() -> None:
    """Verify `main(['--health-check'])` exits with status code 0."""
    exit_code = main(["--health-check"])
    assert exit_code == 0
