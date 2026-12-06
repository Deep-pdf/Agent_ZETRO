"""Phase 19 tests A-M: Unified ConfigManager, GUI <-> Terminal sync, persistence, backup, migration."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from config.config_manager import ConfigManager
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.main_window import ZetroMainWindow
from memory.manager import MemoryManager
from security.permissions import PermissionManager, PermissionMode
from tasks.manager import TaskManager


def _build_window(
    cm: ConfigManager,
    tmp_path: Path,
) -> ZetroMainWindow:
    settings = cm.to_settings()
    router = AIRouter(settings)
    mem = MemoryManager(db_path=tmp_path / "mem.sqlite3")
    brain = ZetroBrain(router, memory_manager=mem)
    tm = TaskManager(db_path=tmp_path / "mem.sqlite3")
    perm_mode, perm_dirs = cm.to_permission_settings(settings.allowed_dirs)
    pm = PermissionManager(
        allowed_dirs=perm_dirs,
        mode=perm_mode,
        base_dir=tmp_path,
    )
    return ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=cm.to_theme_config(),
        voice_settings=cm.to_voice_settings(),
        task_manager=tm,
        permission_manager=pm,
        config_manager=cm,
        auto_discover=False,
    )


def test_phase19_tests_a_through_i_gui_terminal_persistence_and_restart(
    qapp,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch if False else object,
) -> None:
    """Tests A-I: Set Groq model in GUI -> save -> verify ConfigManager, Router, Terminal -> restart -> terminal <-> GUI sync."""
    cfg_path = tmp_path / "ZETRO" / "config.json"
    cm1 = ConfigManager(
        config_path=cfg_path,
        legacy_prefs_path=tmp_path / "missing_legacy.json",
        use_keyring=False,
    )
    win1 = _build_window(cm1, tmp_path)

    # A & B: Set provider=groq and Groq model to openai/gpt-oss-120b via GUI card + Apply
    win1.settings_screen.provider_combo.setCurrentText("groq")
    win1.settings_screen._provider_cards["groq"].model_combo.setCurrentText("openai/gpt-oss-120b")
    assert win1.settings_screen.groq_model_input.text() == "openai/gpt-oss-120b"
    win1.settings_screen._on_apply()

    # C: ConfigManager contains exact model ID
    assert cm1.get_provider_model("groq") == "openai/gpt-oss-120b"
    assert cm1.to_settings().provider == "groq"

    # D: Provider adapter and router use exact same model
    assert win1._brain.router.get_provider("groq").model == "openai/gpt-oss-120b"
    assert win1._brain.active_provider_name == "groq"
    assert win1._brain.active_model_name == "openai/gpt-oss-120b"

    # E: Terminal displays and uses that model
    win1._on_send_message("/model")
    term_html = win1.terminal_screen.output_view.toPlainText()
    assert "openai/gpt-oss-120b" in term_html
    assert "openai/gpt-oss-120b" in win1.footer_left.text()

    # F & G: Close and restart ZETRO
    win1.close()
    cm2 = ConfigManager(
        config_path=cfg_path,
        legacy_prefs_path=tmp_path / "missing_legacy.json",
        use_keyring=False,
    )
    win2 = _build_window(cm2, tmp_path)
    assert win2._brain.active_provider_name == "groq"
    assert win2._brain.active_model_name == "openai/gpt-oss-120b"
    assert win2.settings_screen.groq_model_input.text() == "openai/gpt-oss-120b"
    assert win2.settings_screen._provider_cards["groq"].model_combo.currentText() == "openai/gpt-oss-120b"
    assert "openai/gpt-oss-120b" in win2.footer_left.text()

    # H: Change model through terminal and verify GUI updates
    win2._on_send_message("/model set llama-3.1-8b-instant")
    assert cm2.get_provider_model("groq") == "llama-3.1-8b-instant"
    assert win2.settings_screen.groq_model_input.text() == "llama-3.1-8b-instant"
    assert win2.settings_screen._provider_cards["groq"].model_combo.currentText() == "llama-3.1-8b-instant"
    assert win2.model_combo.currentText() == "llama-3.1-8b-instant"

    # I: Change provider through GUI and verify terminal updates
    win2.provider_combo.setCurrentText("gemini")
    win2._on_send_message("/provider status")
    assert "ACTIVE PROVIDER=GEMINI" in win2.terminal_screen.output_view.toPlainText()
    assert cm2.to_settings().provider == "gemini"
    win2.close()


def test_phase19_j_no_secrets_in_config_backup_export_or_logs(tmp_path: Path, caplog) -> None:
    """Test J: API credentials never appear in plaintext config.json, .bak, export, or logs."""
    caplog.set_level(logging.DEBUG)
    cfg_path = tmp_path / "ZETRO" / "config.json"
    cm = ConfigManager(
        config_path=cfg_path,
        legacy_prefs_path=tmp_path / "missing_legacy.json",
        use_keyring=False,
    )
    s = cm.to_settings()
    secret_groq = "gsk_super_secret_test_1234567890"
    secret_oai = "sk-super-secret-test-1234567890"
    from dataclasses import replace

    s_with_secrets = replace(s, groq_api_key=secret_groq, openai_api_key=secret_oai, groq_model="openai/gpt-oss-120b")
    cm.save_from_settings(s_with_secrets)
    cm.set_model("groq", "llama-3.3-70b-versatile")
    export_file = cm.export_config(tmp_path / "exported.json")

    for artifact in (cfg_path, cm.backup_path, export_file):
        raw = artifact.read_text(encoding="utf-8")
        assert secret_groq not in raw
        assert secret_oai not in raw
    assert secret_groq not in caplog.text
    assert secret_oai not in caplog.text


def test_phase19_k_l_corruption_recovery_and_legacy_migration(tmp_path: Path) -> None:
    """Tests K & L: Corrupted config.json recovers from .bak; legacy preferences.json migrates cleanly."""
    # L: Legacy migration
    legacy_path = tmp_path / "preferences.json"
    legacy_path.write_text(
        json.dumps(
            {
                "provider": "groq",
                "groq_model": "openai/gpt-oss-120b",
                "free_mode_only": True,
                "permissions": {"mode": "FULL CONTROL", "allowed_dirs": [str(tmp_path)]},
            }
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "ZETRO" / "config.json"
    cm_migrated = ConfigManager(
        config_path=cfg_path,
        legacy_prefs_path=legacy_path,
        use_keyring=False,
    )
    assert cm_migrated.to_settings().provider == "groq"
    assert cm_migrated.get_provider_model("groq") == "openai/gpt-oss-120b"
    assert cm_migrated.to_settings().free_mode_only is True
    assert cm_migrated.to_permission_settings((tmp_path,))[0] == PermissionMode.FULL_CONTROL

    # Create a valid backup by performing a second save, then corrupt config.json
    cm_migrated.set_model("groq", "openai/gpt-oss-120b")
    assert cm_migrated.backup_path.is_file()
    cfg_path.write_text("{corrupted json!!!", encoding="utf-8")

    # K: Corruption recovery restores from .bak
    cm_recovered = ConfigManager(
        config_path=cfg_path,
        legacy_prefs_path=legacy_path,
        use_keyring=False,
    )
    assert cm_recovered.recovered_from_backup is True
    assert cm_recovered.get_provider_model("groq") == "openai/gpt-oss-120b"
