"""Tests for ZETRO Phase 9 Permission Control Center and centralized enforcement."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import threading

from PySide6.QtWidgets import QDialog
import pytest

from config import preferences as prefs_mod
from config.settings import Settings
from interface.approval_dialog import AuthorizationDialog
from interface.screens import SettingsScreen
from interface.theme import ThemeConfig
from providers.base_provider import ProviderResponse
from security.filesystem_index import (
    DriveStatus,
    discover_drives,
    discover_user_folders,
    probe_drive_status,
)
from security.permissions import (
    FileOperation,
    PermissionErrorDetail,
    PermissionManager,
    PermissionMode,
)
from tasks.executor import TaskExecutor
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.builtin_tools import create_default_registry
from tools.search_service import search_filesystem
from voice.config import VoiceSettings


class _StubProvider:
    model = "stub-model"

    def __init__(self, plan: str) -> None:
        self._plan = plan

    def generate(self, messages):
        return ProviderResponse(
            content=self._plan,
            provider="stub",
            model="stub-model",
            routing_reason="test",
        )


class _StubDecision:
    provider_key = "stub"
    fallback_order: tuple[str, ...] = ()
    reason = "test"


class _StubRouter:
    """Minimal router stub for TaskExecutor permission tests."""

    def __init__(self, json_plan: str) -> None:
        self._provider = _StubProvider(json_plan)
        self.active_mode = "stub"
        self.active_provider_name = "stub"
        self.active_model_name = "stub-model"

    def resolve_for_query(self, request_text: str):
        return _StubDecision()

    def get_provider(self, key: str | None = None):
        return self._provider


def test_permission_modes_operation_matrix(tmp_path: Path) -> None:
    """Verify ASK EVERY TIME, PARTIAL PERMISSION, and FULL CONTROL rules."""
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    existing_file = allowed / "existing.txt"
    existing_file.write_text("hello", encoding="utf-8")
    new_file = allowed / "new.txt"

    # 1. ASK EVERY TIME: requires approval for everything, even list/read/create
    pm_ask = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.ASK_EVERY_TIME)
    for op, target in (
        (FileOperation.LIST, allowed),
        (FileOperation.READ, existing_file),
        (FileOperation.CREATE_DIR, allowed / "sub"),
        (FileOperation.CREATE_FILE, new_file),
        (FileOperation.MODIFY, existing_file),
        (FileOperation.DELETE, existing_file),
        (FileOperation.MOVE, existing_file),
        (FileOperation.OVERWRITE, existing_file),
    ):
        needs, _ = pm_ask.requires_approval(op, target)
        assert needs is True, f"ASK EVERY TIME should require approval for {op}"

    # 2. PARTIAL PERMISSION (default): auto-allows list, read, create_dir, new create_file;
    #    requires approval for modify, delete, move, overwrite (including create_file on existing)
    pm_partial = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.PARTIAL_PERMISSION)
    for op, target in (
        (FileOperation.LIST, allowed),
        (FileOperation.READ, existing_file),
        (FileOperation.CREATE_DIR, allowed / "sub"),
        (FileOperation.CREATE_FILE, new_file),
    ):
        needs, _ = pm_partial.requires_approval(op, target)
        assert needs is False, f"PARTIAL PERMISSION should allow {op}"

    for op, target in (
        (FileOperation.CREATE_FILE, existing_file),
        (FileOperation.MODIFY, existing_file),
        (FileOperation.DELETE, existing_file),
        (FileOperation.MOVE, existing_file),
        (FileOperation.OVERWRITE, existing_file),
    ):
        needs, _ = pm_partial.requires_approval(op, target)
        assert needs is True, f"PARTIAL PERMISSION should require approval for {op}"

    # 3. FULL CONTROL: auto-allows normal operations inside approved directories
    pm_full = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.FULL_CONTROL)
    for op, target in (
        (FileOperation.LIST, allowed),
        (FileOperation.READ, existing_file),
        (FileOperation.CREATE_DIR, allowed / "sub"),
        (FileOperation.CREATE_FILE, existing_file),
        (FileOperation.MODIFY, existing_file),
        (FileOperation.DELETE, existing_file),
        (FileOperation.MOVE, existing_file),
        (FileOperation.OVERWRITE, existing_file),
    ):
        needs, _ = pm_full.requires_approval(op, target)
        assert needs is False, f"FULL CONTROL should allow {op} inside approved dir"


def test_tool_registry_enforces_permissions_centrally(tmp_path: Path) -> None:
    """ToolRegistry blocks unapproved calls in ASK EVERY TIME and allows when approved=True."""
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    sample = allowed / "note.txt"
    sample.write_text("alpha", encoding="utf-8")

    registry = create_default_registry()
    pm = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.ASK_EVERY_TIME)

    res = registry.execute("read_file", {"path": str(sample)}, pm, approved=False)
    assert res.success is False
    assert "approval required" in (res.error or "").lower()

    res_ok = registry.execute("read_file", {"path": str(sample)}, pm, approved=True)
    assert res_ok.success is True
    assert res_ok.output["content"] == "alpha"


def test_blocks_traversal_unauthorized_and_protected_even_in_full_control(tmp_path: Path) -> None:
    """Allowlist modes block outside paths; FULL CONTROL allows outside OS paths but still blocks .env and Windows dirs."""
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("user_file", encoding="utf-8")
    env_file = allowed / ".env"
    env_file.write_text("API_KEY=123", encoding="utf-8")

    pm_partial = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.PARTIAL_PERMISSION)
    with pytest.raises(PermissionErrorDetail):
        pm_partial.validate_path(str(allowed / ".." / "outside.txt"))
    with pytest.raises(PermissionErrorDetail):
        pm_partial.validate_path(str(outside))

    pm_full = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.FULL_CONTROL)
    assert pm_full.validate_path(str(outside)) == outside.resolve()

    with pytest.raises(PermissionErrorDetail):
        pm_full.validate_path(str(env_file))

    if sys.platform.startswith("win"):
        with pytest.raises(PermissionErrorDetail):
            pm_full.validate_path(r"C:\Windows\System32\drivers\etc\hosts")
        with pytest.raises(PermissionErrorDetail):
            pm_full.add_directory(Path(r"C:\Windows"))


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows NTFS junction test")
def test_blocks_windows_junction_escape(tmp_path: Path) -> None:
    """Windows NTFS junctions inside an approved directory must be rejected."""
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "secret.txt").write_text("classified", encoding="utf-8")
    junction = allowed / "escape_link"

    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(outside_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"mklink /J unavailable in test environment: {proc.stderr}")

    pm = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.FULL_CONTROL)
    with pytest.raises(PermissionErrorDetail, match="junction|symlink|symbolic"):
        pm.validate_path(str(junction / "secret.txt"))


def test_executor_policy_revocation_mid_execution(tmp_path: Path) -> None:
    """If emergency_revoke() happens while waiting for approval, approved step must still fail."""
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    target_dir = allowed / "demo"

    plan = (
        '{"action": "tool_call", "tool": "create_directory", "args": {"path": "'
        + str(target_dir).replace("\\", "\\\\")
        + '"}, "thought": "Create demo folder"}'
    )
    tm = TaskManager(db_path=tmp_path / "tasks.db")
    pm = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.ASK_EVERY_TIME, base_dir=tmp_path)
    executor = TaskExecutor(
        router=_StubRouter(plan),
        task_manager=tm,
        tool_registry=create_default_registry(),
        permission_manager=pm,
    )
    record, _ = tm.create_task("create demo folder", source="text", provider="stub", model="stub-model")

    def on_approval(task_id: str) -> None:
        # Revoke policy before approving!
        pm.emergency_revoke()
        approvals = tm.list_approvals(task_id)
        for appr in approvals:
            tm.resolve_approval(appr.id, True)
            executor.approval_coordinator.resolve(appr.id, True)

    result = executor.execute(record.id, record.original_request, on_approval_requested=on_approval)
    assert result.status == TaskStatus.CANCELLED
    updated = tm.get_task(record.id)
    assert updated is not None
    assert updated.status == TaskStatus.CANCELLED
    assert not target_dir.exists()


def test_permission_preferences_persistence(tmp_path: Path) -> None:
    """Permission mode and approved directories persist cleanly in memory/preferences.json."""
    pref_file = tmp_path / "preferences.json"

    dir_a = (tmp_path / "dir_a").resolve()
    dir_a.mkdir()
    prefs_mod.save_permission_preferences(PermissionMode.FULL_CONTROL, (dir_a,), prefs_path=pref_file)

    mode, dirs = prefs_mod.load_permission_preferences((tmp_path,), prefs_path=pref_file)
    assert mode == PermissionMode.FULL_CONTROL
    assert dirs == (dir_a,)


def test_authorization_dialog_and_settings_ui(qapp, tmp_path: Path) -> None:
    """Verify AuthorizationDialog approve/deny/close and SettingsScreen Permission Control Center."""
    dlg_approve = AuthorizationDialog(
        task_id="T1",
        operation="create_file",
        target_path=str(tmp_path / "a.txt"),
        exists=False,
        reason="Test approval",
    )
    dlg_approve.approve_button.click()
    assert dlg_approve.result() == QDialog.DialogCode.Accepted

    dlg_deny = AuthorizationDialog(
        task_id="T2",
        operation="overwrite",
        target_path=str(tmp_path / "b.txt"),
        exists=True,
        reason="Test deny",
    )
    dlg_deny.deny_button.click()
    assert dlg_deny.result() == QDialog.DialogCode.Rejected

    dlg_close = AuthorizationDialog(
        task_id="T3",
        operation="delete",
        target_path=str(tmp_path / "c.txt"),
        exists=True,
        reason="Test close",
    )
    dlg_close.reject()
    assert dlg_close.result() == QDialog.DialogCode.Rejected

    allowed = tmp_path / "ws"
    allowed.mkdir()
    pm = PermissionManager(allowed_dirs=(allowed,), mode=PermissionMode.PARTIAL_PERMISSION, base_dir=tmp_path)
    settings = Settings(
        app_name="ZETRO",
        provider="ollama",
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        openai_api_key="",
        openai_model="gpt-4o-mini",
        ollama_base_url="http://localhost:11434",
        ollama_model="llama3.2",
        log_level="INFO",
        log_dir=tmp_path / "logs",
        db_path=tmp_path / "mem.db",
        base_dir=tmp_path,
        allowed_dirs=(allowed,),
        require_confirmation=True,
    )
    screen = SettingsScreen(settings, ThemeConfig(), VoiceSettings(), permission_manager=pm)
    emitted: list[bool] = []
    screen.permissions_changed.connect(lambda: emitted.append(True))

    screen.perm_mode_combo.setCurrentText(PermissionMode.FULL_CONTROL_DISPLAY)
    assert pm.mode == PermissionMode.FULL_CONTROL
    assert PermissionMode.DESCRIPTIONS[PermissionMode.FULL_CONTROL] in screen.perm_mode_desc.text()
    assert screen.discovered_drives_list.count() >= 1
    assert len(emitted) >= 1

    screen.revoke_button.click()
    assert pm.mode == PermissionMode.ASK_EVERY_TIME
    assert pm.allowed_dirs == (tmp_path.resolve(),)
    assert screen.approved_dirs_list.count() == 1


def test_full_control_global_crud_operations_outside_allowlist(tmp_path: Path) -> None:
    """FULL CONTROL allows create, list, read, edit, overwrite, move, delete outside allowed_dirs."""
    only_allowed = tmp_path / "only_allowed"
    only_allowed.mkdir()
    external_root = tmp_path / "external area"
    external_root.mkdir()

    pm = PermissionManager(allowed_dirs=(only_allowed,), mode=PermissionMode.FULL_CONTROL)
    registry = create_default_registry()

    folder = external_root / "yo yo"
    r_dir = registry.execute("create_directory", {"path": str(folder)}, pm)
    assert r_dir.success is True
    assert folder.is_dir()

    file_a = folder / "notes file.txt"
    r_create = registry.execute("create_text_file", {"path": str(file_a), "content": "hello world"}, pm)
    assert r_create.success is True
    assert file_a.read_text(encoding="utf-8") == "hello world"

    r_list = registry.execute("list_directory", {"path": str(folder)}, pm)
    assert r_list.success is True
    assert any(e["name"] == "notes file.txt" for e in r_list.output["entries"])

    r_read = registry.execute("read_file", {"path": str(file_a)}, pm)
    assert r_read.success is True
    assert r_read.output["content"] == "hello world"

    r_edit = registry.execute(
        "edit_text_file",
        {"path": str(file_a), "target_text": "world", "replacement_text": "ZETRO"},
        pm,
    )
    assert r_edit.success is True
    assert file_a.read_text(encoding="utf-8") == "hello ZETRO"

    r_overwrite = registry.execute(
        "create_text_file",
        {"path": str(file_a), "content": "overwritten", "overwrite": True},
        pm,
    )
    assert r_overwrite.success is True
    assert file_a.read_text(encoding="utf-8") == "overwritten"

    file_b = folder / "renamed notes.txt"
    r_move = registry.execute(
        "move_path",
        {"source": str(file_a), "destination": str(file_b)},
        pm,
    )
    assert r_move.success is True
    assert file_b.is_file() and not file_a.exists()

    r_del = registry.execute("delete_file", {"path": str(file_b)}, pm)
    assert r_del.success is True
    assert not file_b.exists()


def test_dynamic_drive_and_user_folder_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify drive status classification (Accessible, Access denied, Disconnected) and user folders."""
    drives = discover_drives()
    assert len(drives) >= 1
    folders = discover_user_folders()
    assert "Home" in folders and "Downloads" in folders

    disconnected = probe_drive_status(tmp_path / "missing_drive_z", drive_type="removable")
    assert disconnected.status == DriveStatus.DISCONNECTED

    def _raise_perm(path):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(os, "scandir", _raise_perm)
    denied = probe_drive_status(tmp_path, drive_type="fixed")
    assert denied.status == DriveStatus.ACCESS_DENIED


def test_incremental_search_service_filtering_secrets_and_cancellation(tmp_path: Path) -> None:
    """Verify bounded incremental search, content search, secret skipping, and cancellation."""
    root = tmp_path / "scan root"
    root.mkdir()
    sub = root / "nested folder"
    sub.mkdir()
    for idx in range(25):
        (sub / f"doc_{idx}.txt").write_text(f"payload {idx}", encoding="utf-8")
    (sub / "target_hit.md").write_text("needle in haystack", encoding="utf-8")
    (sub / ".env").write_text("SECRET_TOKEN=needle", encoding="utf-8")
    (sub / "credentials.json").write_text('{"api_key": "needle"}', encoding="utf-8")

    pm = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL)
    summary = search_filesystem(
        pm,
        pattern="*",
        directory=str(root),
        extensions=".md,.txt",
        content_query="needle",
        max_results=10,
    )
    assert summary.cancelled is False
    assert any(m.endswith("target_hit.md") for m in summary.matches)
    assert not any(".env" in m or "credentials.json" in m for m in summary.matches)

    cancel_evt = threading.Event()
    cancel_evt.set()
    cancelled = search_filesystem(pm, pattern="*", directory=str(root), cancel_event=cancel_evt)
    assert cancelled.cancelled is True

