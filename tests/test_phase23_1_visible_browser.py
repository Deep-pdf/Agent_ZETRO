"""Comprehensive Phase 23.1 tests: Dedicated visible browser, ZETRO pointer overlay,
BrowserController, ConfigManager persistence, AGENT CONTROL GUI, and multi-step site search."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from browser.controller import BrowserController
from browser.engine import BrowserEngine, BrowserError
from config.config_manager import BrowserConfigSettings, ConfigManager
from providers.base_provider import ProviderResponse
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutionEngine
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tasks.planner import TaskPlanner
from tools.builtin_tools import create_default_registry


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def local_search_site(tmp_path: Path):
    site_dir = tmp_path / "site"
    site_dir.mkdir()

    (site_dir / "index.html").write_text(
        """<!doctype html>
<html>
<head><title>Local Search Home</title></head>
<body>
  <h1>ZETRO Local Search</h1>
  <form action="/results.html" method="get">
    <label for="q">Search Query</label>
    <input id="q" name="q" type="text" placeholder="Search..." />
    <button type="submit">Search</button>
  </form>
  <button id="ping_btn" type="button" onclick="document.getElementById('ping_out').innerText='PING_OK'">Ping Button</button>
  <p id="ping_out">WAITING</p>
</body>
</html>""",
        encoding="utf-8",
    )
    (site_dir / "results.html").write_text(
        """<!doctype html>
<html>
<head><title>Python programming tutorials - Search Results</title></head>
<body>
  <h1>Search Results</h1>
  <ol>
    <li><a href="https://docs.python.org/3/tutorial/">The Python Tutorial — Python Documentation</a></li>
    <li><a href="https://realpython.com/">Real Python — Python Tutorials</a></li>
    <li><a href="https://www.learnpython.org/">Learn Python — Free Interactive Python Tutorial</a></li>
    <li><a href="https://www.w3schools.com/python/">W3Schools Python Tutorial</a></li>
  </ol>
</body>
</html>""",
        encoding="utf-8",
    )

    handler = partial(_QuietHandler, directory=str(site_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


class _StubRouter:
    active_provider_name = "mock"
    active_model_name = "mock-model"
    active_mode = "mock"

    def resolve_for_query(self, _query: str):
        return type(
            "RouteDecision",
            (),
            {"provider": "mock", "provider_key": "mock", "model": "mock-model", "reason": "test"},
        )()

    def get_provider(self, _key: str | None = None):
        return type(
            "MockProv",
            (),
            {
                "name": "local",
                "model": "mock-model",
                "provider_name": "mock",
                "generate": lambda *a, **kw: ProviderResponse(
                    content="ok", provider="mock", model="mock-model", routing_reason="test"
                ),
            },
        )()

    def is_local_provider(self, _key: str | None = None) -> bool:
        return True


def test_visible_browser_default_and_controller_api(local_search_site: str, tmp_path: Path) -> None:
    default_engine = BrowserEngine()
    assert default_engine.headless is False  # Phase 23.1: visible by default

    ctrl = BrowserController(BrowserEngine(headless=False, default_timeout_ms=10000))
    try:
        res_open = ctrl.open_browser(url=f"{local_search_site}/index.html", visible=True)
        assert res_open["running"] is True
        assert res_open["headless"] is False
        assert ctrl.get_page_title() == "Local Search Home"
        assert f"{local_search_site}/index.html" in ctrl.get_current_url()

        # Viewport-clamped pointer movement & click
        mv = ctrl.move_pointer(5000, -20)
        assert mv["x"] == BrowserEngine.VIEWPORT_WIDTH - 1
        assert mv["y"] == 0.0

        # Refresh & tab switching
        ctrl.refresh_page()
        ctrl.new_tab(f"{local_search_site}/results.html")
        tabs = ctrl.list_tabs()
        assert len(tabs["tabs"]) == 2
        ctrl.switch_tab(0)
        assert ctrl.get_page_title() == "Local Search Home"
        ctrl.close_tab(1)
        assert len(ctrl.list_tabs()["tabs"]) == 1

        # Screenshot
        shot = ctrl.take_screenshot(str(tmp_path / "visible.png"))
        assert Path(shot["screenshot_path"]).is_file()
    finally:
        ctrl.close_browser()


def test_visible_agent_pointer_overlay_states_and_removal(local_search_site: str) -> None:
    engine = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast")
    ctrl = BrowserController(engine)
    try:
        ctrl.open_browser(url=f"{local_search_site}/index.html", visible=False)
        ctrl.click_element_by_text("Ping Button")
        assert ctrl.find_text("PING_OK")["found"] is True

        # Verify #zetro-agent-pointer-root exists and has pointer-events: none
        has_overlay = engine._run_on_worker(
            lambda: engine._active_page_sync().evaluate(
                """() => {
                    const el = document.getElementById('zetro-agent-pointer-root');
                    if (!el) return null;
                    return getComputedStyle(el).pointerEvents;
                }"""
            )
        )
        assert has_overlay == "none"

        # Disable pointer -> cleanly removed
        engine.set_pointer_enabled(False)
        still_present = engine._run_on_worker(
            lambda: engine._active_page_sync().evaluate(
                "() => Boolean(document.getElementById('zetro-agent-pointer-root'))"
            )
        )
        assert still_present is False
    finally:
        ctrl.close_browser()


def test_browser_closure_recovery(local_search_site: str) -> None:
    engine = BrowserEngine(headless=True)
    ctrl = BrowserController(engine)
    try:
        ctrl.open_browser(url=f"{local_search_site}/index.html", visible=False)
        # Simulate unexpected browser closure
        engine._run_on_worker(lambda: engine._browser.close())
        with pytest.raises(BrowserError):
            ctrl.read_page()
        # Recover cleanly on next open_browser
        res = ctrl.open_browser(url=f"{local_search_site}/results.html", visible=False)
        assert res["running"] is True
        assert "Search Results" in ctrl.get_page_title()
    finally:
        ctrl.close_browser()


def test_config_manager_persists_all_browser_settings(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cm = ConfigManager(config_path=cfg_path, use_keyring=False)
    custom = BrowserConfigSettings(
        browser_enabled=True,
        browser_executable="C:/custom/chrome.exe",
        browser_startup_mode="auto_start",
        visible_browser_enabled=True,
        agent_pointer_enabled=False,
        pointer_animation_speed="fast",
        screenshot_refresh_interval_ms=2000,
        navigation_timeout_ms=18000,
        default_browser_session="isolated",
        download_directory=str(tmp_path / "downloads"),
    )
    cm.save_browser_settings(custom)

    cm2 = ConfigManager(config_path=cfg_path, use_keyring=False)
    loaded = cm2.to_browser_settings()
    assert loaded == custom


def test_agent_control_gui_tab_and_settings(qapp, tmp_path: Path) -> None:
    from interface.agent_control_screen import AgentControlScreen

    cm = ConfigManager(config_path=tmp_path / "gui_cfg.json", use_keyring=False)
    screen = AgentControlScreen(browser_engine=BrowserEngine(headless=True), config_manager=cm)
    assert "OFFLINE" in screen.conn_status_label.text()

    screen.pointer_speed_combo.setCurrentText("fast")
    screen.timeout_spin.setValue(15000)
    screen._on_save_settings()
    assert cm.to_browser_settings().pointer_animation_speed == "fast"
    assert cm.to_browser_settings().navigation_timeout_ms == 15000
    screen.stop_live_preview()
    screen.close()


def test_multi_step_site_search_planner_and_execution(local_search_site: str, tmp_path: Path) -> None:
    engine = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast")
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tasks = TaskManager(db_path=tmp_path / "site_search.db")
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

    try:
        # 1. Verify Google acceptance prompt produces a valid visible multi-step plan
        rec_g, _ = tasks.create_task("Google search", "Open Google, search for Python programming tutorials, and tell me the first three visible result titles.")
        google_plan = planner.create_plan(
            task_id=rec_g.id,
            request_text="Open Google, search for Python programming tutorials, and tell me the first three visible result titles.",
        )
        assert google_plan.plan is not None
        assert google_plan.plan.steps[0].tool_name == "browser_open"
        assert google_plan.plan.steps[0].arguments["headless"] is False
        assert any(s.tool_name == "browser_inspect" for s in google_plan.plan.steps)
        assert any(s.tool_name == "browser_click" for s in google_plan.plan.steps)
        assert any(s.tool_name == "browser_type" for s in google_plan.plan.steps)
        assert any(s.tool_name == "browser_extract_links" for s in google_plan.plan.steps)

        # 2. Execute sequential search workflow against local_search_site (approving Enter key cleanly)
        plan = google_plan.plan
        plan.steps[0].arguments = {"url": f"{local_search_site}/index.html", "headless": True}

        def _auto_approve(tid: str) -> None:
            for app in tasks.list_approvals(tid):
                if getattr(app, "approved", None) is None:
                    tasks.resolve_approval(app.id, True)
                    executor.approval_coordinator.resolve(app.id, True)

        outcome = executor.execute_plan(
            task_id=rec_g.id,
            plan=plan,
            on_approval_requested=_auto_approve,
        )
        assert outcome.status == TaskStatus.COMPLETED, f"Expected COMPLETED, got {outcome.status}: {outcome.error}"
        snap = engine.status_snapshot()
        assert "results.html" in snap.url
    finally:
        engine.close()
