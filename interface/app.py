"""Application launcher for the ZETRO PySide6 desktop GUI."""

from __future__ import annotations

import logging
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from config.config_manager import ConfigManager
from config.logging_config import setup_logging
from config.settings import Settings
from core.brain import ZetroBrain
from core.health import run_health_check
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig, build_stylesheet
from memory.manager import MemoryManager
from providers.base_provider import ProviderError
from security.permissions import PermissionManager
from tasks.manager import TaskManager


def launch_gui(
    settings: Settings | None = None,
    config_manager: ConfigManager | None = None,
) -> int:
    """Initialize services and start the ZETRO RobCo/Pip-Boy desktop GUI."""
    cm = config_manager if config_manager is not None else (ConfigManager() if settings is None else None)
    active_settings = settings if settings is not None else cm.to_settings()
    logger = setup_logging(
        log_level=active_settings.log_level,
        log_dir=active_settings.log_dir,
    )

    theme = cm.to_theme_config() if cm is not None else ThemeConfig()
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
    app.setApplicationName(active_settings.app_name)
    app.setStyleSheet(build_stylesheet(theme))

    report = run_health_check(active_settings)
    fatal_checks = [
        item
        for item in report.checks
        if not item.passed
        and item.name in {"Python Version", "Project Directories", "Configuration Validation"}
    ]
    if fatal_checks:
        logger.error("Health check failed before GUI launch.")
        QMessageBox.critical(None, "ZETRO STARTUP FAULT", report.format_report())
        return 1

    provider_warnings = [item for item in report.checks if not item.passed]
    if provider_warnings:
        logger.warning(
            "Starting GUI with unconfigured active provider: %s",
            "; ".join(f"{item.name}: {item.message}" for item in provider_warnings),
        )

    memory_manager: MemoryManager | None = None
    try:
        memory_manager = MemoryManager(db_path=active_settings.db_path)
    except Exception as exc:
        logging.getLogger("zetro.gui").warning(
            "Could not initialize persistent memory (%s); continuing without memory.",
            type(exc).__name__,
        )

    try:
        router = AIRouter(active_settings)
        brain = ZetroBrain(router, memory_manager=memory_manager)
    except ProviderError as exc:
        logger.error("Failed to initialize AI router for GUI: %s", exc)
        QMessageBox.critical(None, "ZETRO CONFIGURATION FAULT", str(exc))
        return 1

    task_manager: TaskManager | None = None
    try:
        task_manager = TaskManager(db_path=active_settings.db_path)
    except Exception as exc:
        logging.getLogger("zetro.gui").warning(
            "Could not initialize TaskManager (%s); continuing without task center.",
            type(exc).__name__,
        )

    voice_settings = cm.to_voice_settings() if cm is not None else None
    if cm is not None:
        perm_mode, perm_dirs = cm.to_permission_settings(active_settings.allowed_dirs)
        win_w, win_h = cm.to_ui_geometry()
    else:
        from config.preferences import load_permission_preferences, load_voice_preferences

        voice_settings = load_voice_preferences()
        perm_mode, perm_dirs = load_permission_preferences(active_settings.allowed_dirs)
        win_w, win_h = 1240, 800

    permission_manager = PermissionManager(
        allowed_dirs=perm_dirs,
        require_confirmation=active_settings.require_confirmation,
        mode=perm_mode,
        base_dir=active_settings.base_dir,
    )
    window = ZetroMainWindow(
        settings=active_settings,
        brain=brain,
        theme=theme,
        voice_settings=voice_settings,
        task_manager=task_manager,
        permission_manager=permission_manager,
        config_manager=cm,
    )
    window.resize(win_w, win_h)
    if provider_warnings:
        for item in provider_warnings:
            window.terminal_screen.append_system_message(
                f"{item.name}: {item.message}. Enter and save your API key in Settings -> Cloud AI Providers.",
                is_error=False,
            )
        window.switch_tab(window.TAB_NAMES.index("SETTINGS"))  # Open [ SETTINGS ] so user can enter API key directly
    window.show()
    logger.info(
        "Started ZETRO GUI (provider=%s, model=%s, config=%s)",
        brain.active_provider_name,
        brain.active_model_name,
        cm.config_path if cm is not None else "in-memory",
    )
    return app.exec() if owns_app else 0


if __name__ == "__main__":
    sys.exit(launch_gui())
