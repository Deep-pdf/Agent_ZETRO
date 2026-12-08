"""Phase 23.1.2 regression tests: TaskApproval contract, ApprovalDialog, GUI safety,
context-aware browser permission policy (ASK EVERY TIME / PARTIAL / FULL CONTROL),
and task pause/resume continuation."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication, QDialog

from browser.engine import BrowserEngine
from browser.security import evaluate_browser_permission
from core.brain import ZetroBrain
from core.router import AIRouter
from interface.approval_dialog import AuthorizationDialog, parse_approval_request
from interface.main_window import ZetroMainWindow
from interface.theme import ThemeConfig
from providers.base_provider import ProviderResponse
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutionEngine
from tasks.manager import TaskManager
from tasks.models import TaskApproval, TaskStatus
from tasks.planner import TaskPlanner
from tools.builtin_tools import create_default_registry


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def search_site(tmp_path: Path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "youtube.html").write_text(
        """<!doctype html>
<html><head><title>YouTube Mock</title></head><body>
  <form action="/results.html" method="get">
    <input name="search_query" type="text" role="combobox" aria-label="Search YouTube" placeholder="Search" />
    <button type="submit">Search</button>
  </form>
</body></html>""",
        encoding="utf-8",
    )
    (site / "results.html").write_text(
        """<!doctype html>
<html><head><title>Results</title></head><body>
  <a href="/watch?v=1">Video One</a>
  <a href="/watch?v=2">Video Two</a>
  <a href="/watch?v=3">Video Three</a>
</body></html>""",
        encoding="utf-8",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(site)))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


class _StubProvider:
    def __init__(self, name: str = "local", model: str = "m1") -> None:
        self.name = name
        self.model = model

    def generate(self, *_args, **_kwargs) -> ProviderResponse:
        return ProviderResponse(content="ok", provider=self.name, model=self.model, routing_reason="test")


class _StubRouter:
    active_provider_name = "mock"
    active_model_name = "mock-model"
    active_mode = "mock"

    def resolve_for_query(self, _query: str):
        return type("RouteDecision", (), {"provider": "mock", "provider_key": "mock", "model": "mock-model", "reason": "test"})()

    def get_provider(self, _key: str | None = None):
        return _StubProvider("local", "mock-model")

    def is_local_provider(self, _key: str | None = None) -> bool:
        return True


def test_task_approval_contract_and_adapter() -> None:
    app = TaskApproval(
        id=42,
        task_id="TSK-1",
        action_name="browser_press_key",
        action_detail='{"tool": "browser_press_key", "operation": "BROWSER_SENSITIVE", "path": "https://example.com", "reason": "Form submit"}',
        decision="PENDING",
        created_at="2026-12-08T00:00:00Z",
        decided_at=None,
    )
    assert app.decision == "PENDING"
    assert not hasattr(app, "status")
    info = parse_approval_request(app, permission_mode=PermissionMode.PARTIAL_PERMISSION)
    assert info["approval_id"] == 42
    assert info["tool"] == "browser_press_key"
    assert info["target_path"] == "https://example.com"
    assert info["permission_mode"] == PermissionMode.PARTIAL_PERMISSION

    # Missing/non-JSON optional metadata handled safely
    app_sparse = TaskApproval(
        id=7,
        task_id="TSK-2",
        action_name="browser_click",
        action_detail="",
        decision="PENDING",
        created_at="2026-12-08T00:00:00Z",
        decided_at=None,
    )
    info2 = parse_approval_request(app_sparse)
    assert info2["approval_id"] == 7
    assert info2["operation"] == "browser_click"
    assert info2["target_path"] == ""


def test_authorization_dialog_rendering_and_choices(qapp: QApplication) -> None:
    dlg = AuthorizationDialog(
        task_id="TSK-99",
        operation="BROWSER_SENSITIVE",
        target_path="https://shop.example/checkout",
        exists=False,
        reason="Purchase confirmation required.",
        task_name="Checkout Test",
        tool_name="browser_click",
        description="Click Pay Now",
        risk_level="HIGH",
        permission_mode=PermissionMode.FULL_CONTROL,
    )
    assert dlg.approve_button.text() == "[ APPROVE ONCE ]"
    assert dlg.deny_button.text() == "[ DENY ]"
    assert dlg.cancel_task_button.text() == "[ CANCEL TASK ]"

    dlg.approve_button.click()
    assert dlg.decision_choice == "APPROVE_ONCE"

    dlg2 = AuthorizationDialog("TSK-99", "OP", "", False, "Reason")
    dlg2.deny_button.click()
    assert dlg2.decision_choice == "DENY"

    dlg3 = AuthorizationDialog("TSK-99", "OP", "", False, "Reason")
    dlg3.cancel_task_button.click()
    assert dlg3.decision_choice == "CANCEL_TASK"


def test_gui_approval_handler_handles_empty_resolved_and_multiple_pending(
    qapp: QApplication,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "gui_app.db"
    from config.settings import Settings
    settings = Settings(provider="gemini", db_path=db_path)
    brain = ZetroBrain(AIRouter(settings, providers={"gemini": _StubProvider("gemini", "m1")}))
    tm = TaskManager(db_path=db_path)
    win = ZetroMainWindow(
        settings=settings,
        brain=brain,
        theme=ThemeConfig(typing_animation_enabled=False),
        task_manager=tm,
        auto_discover=False,
    )
    try:
        rec, _ = tm.create_task("Test GUI approvals", source="text")

        # 1. Empty approval list -> no crash, no dialog
        with patch.object(AuthorizationDialog, "exec") as mock_exec:
            win._on_worker_approval_requested(rec.id)
            mock_exec.assert_not_called()

        # 2. Already-approved & already-denied requests -> ignored
        a1 = tm.request_approval(rec.id, "browser_click", "{}")
        tm.resolve_approval(a1.id, True)
        a2 = tm.request_approval(rec.id, "browser_click", "{}")
        tm.resolve_approval(a2.id, False)
        with patch.object(AuthorizationDialog, "exec") as mock_exec:
            win._on_worker_approval_requested(rec.id)
            mock_exec.assert_not_called()

        # 3. Multiple pending approvals -> opens dialog for latest pending without crashing
        a3 = tm.request_approval(rec.id, "browser_press_key", '{"tool": "browser_press_key", "reason": "Submit"}')
        a4 = tm.request_approval(rec.id, "browser_click", '{"tool": "browser_click", "target": "Buy Now"}')
        with patch.object(AuthorizationDialog, "exec", return_value=QDialog.DialogCode.Accepted):
            # decision_choice defaults to DENY unless _on_approve_once clicked; verify no crash
            win._on_worker_approval_requested(rec.id)
        updated_a4 = [a for a in tm.list_approvals(rec.id) if a.id == a4.id][0]
        assert updated_a4.decision in {"APPROVED", "DENIED"}
    finally:
        win.close()


def test_context_aware_browser_permission_policy() -> None:
    search_ctx = {"running": True, "is_search_box": True}
    form_ctx = {"running": True, "is_search_box": False}

    # Search Enter under PARTIAL PERMISSION & FULL CONTROL -> allowed (LOW risk)
    for mode in (PermissionMode.PARTIAL_PERMISSION, PermissionMode.FULL_CONTROL):
        needs, risk, _ = evaluate_browser_permission(
            "browser_press_key", {"key": "Enter"}, mode, page_context=search_ctx
        )
        assert needs is False
        assert risk == "LOW"

        # Sensitive form Enter / purchase click still requires approval even in FULL CONTROL!
        needs_form, risk_form, _ = evaluate_browser_permission(
            "browser_press_key", {"key": "Enter"}, mode, page_context=form_ctx
        )
        assert needs_form is True
        assert risk_form == "HIGH"

        needs_buy, risk_buy, _ = evaluate_browser_permission(
            "browser_click", {"target": "Buy Now"}, mode, page_context=search_ctx
        )
        assert needs_buy is True
        assert risk_buy == "HIGH"

    # ASK EVERY TIME requires approval for interactive actions
    needs_ask, risk_ask, _ = evaluate_browser_permission(
        "browser_open", {"url": "https://example.com"}, PermissionMode.ASK_EVERY_TIME
    )
    assert needs_ask is True
    assert risk_ask == "MEDIUM"


@pytest.mark.parametrize(
    "mode",
    [PermissionMode.ASK_EVERY_TIME, PermissionMode.PARTIAL_PERMISSION, PermissionMode.FULL_CONTROL],
)
def test_youtube_search_sequence_across_all_permission_modes(
    search_site: str,
    tmp_path: Path,
    mode: str,
) -> None:
    engine = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast")
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=mode, base_dir=tmp_path)
    tasks = TaskManager(db_path=tmp_path / f"yt_{mode.replace(' ', '_')}.db")
    resolver = SmartPathResolver(permission_manager=perms)
    router = _StubRouter()

    planner = TaskPlanner(
        router=router,  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
        path_resolver=resolver,
    )
    executor = TaskExecutionEngine(
        router=router,  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
        task_manager=tasks,
        path_resolver=resolver,
    )

    approval_calls = 0

    def _on_approval(tid: str) -> None:
        nonlocal approval_calls
        approval_calls += 1
        for app in tasks.list_approvals(tid):
            if app.decision == "PENDING":
                tasks.resolve_approval(app.id, True)
                executor.approval_coordinator.resolve(app.id, True)

    prompt = "Open YouTube, search for Python tutorials for beginners, and tell me the first three visible video titles."
    try:
        rec, _ = tasks.create_task("YT Search", prompt)
        plan_out = planner.create_plan(task_id=rec.id, request_text=prompt)
        assert plan_out.plan is not None
        plan = plan_out.plan
        plan.steps[0].arguments = {"url": f"{search_site}/youtube.html", "headless": True}

        outcome = executor.execute_plan(
            task_id=rec.id,
            plan=plan,
            on_approval_requested=_on_approval,
        )
        assert outcome.status == TaskStatus.COMPLETED, f"Mode={mode}: {outcome.error}"
        assert "results.html" in engine.get_current_url()
        if mode in {PermissionMode.PARTIAL_PERMISSION, PermissionMode.FULL_CONTROL}:
            # Search Enter inside searchbox must NOT trigger an approval interrupt!
            assert approval_calls == 0
        else:
            # ASK EVERY TIME must prompt for interactive steps and resume cleanly
            assert approval_calls >= 1
    finally:
        engine.close()
