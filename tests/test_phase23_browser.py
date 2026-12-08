"""Comprehensive Phase 23 tests: Playwright BrowserEngine, 16 tools, security, web research, and GUI."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from browser.engine import BrowserEngine, BrowserError
from browser.security import (
    is_destructive_guess_target,
    is_sensitive_browser_action,
    redact_browser_secrets,
    validate_browser_url,
)
from core.router import AIRouter
from providers.base_provider import ProviderResponse
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutionEngine
from tasks.manager import TaskManager
from tasks.models import PlanStep, RetryPolicy, TaskPlan, TaskStatus, VerificationSpec
from tasks.planner import TaskPlanner
from tools.builtin_tools import create_default_registry


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def local_site(tmp_path: Path):
    """Serve deterministic local HTML pages for Playwright browser tests."""
    site_dir = tmp_path / "site"
    site_dir.mkdir()

    (site_dir / "search.html").write_text(
        """<!doctype html>
<html>
<head><title>Local Search Results</title></head>
<body>
  <h1>Python 3.13 Search Results</h1>
  <ul>
    <li><a href="/source1.html">Python 3.13 Free-Threaded Mode</a></li>
    <li><a href="/source2.html">Python 3.13 JIT Compiler</a></li>
    <li><a href="/source3.html">Python 3.13 Improved REPL</a></li>
  </ul>
</body>
</html>""",
        encoding="utf-8",
    )
    (site_dir / "source1.html").write_text(
        """<!doctype html>
<html>
<head><title>Source 1: Free-Threaded Python</title></head>
<body>
  <h1>Free-Threaded CPython</h1>
  <p>Python 3.13 introduces experimental support for running without the GIL.</p>
</body>
</html>""",
        encoding="utf-8",
    )
    (site_dir / "source2.html").write_text(
        """<!doctype html>
<html>
<head><title>Source 2: Experimental JIT</title></head>
<body>
  <h1>Copy-and-Patch JIT</h1>
  <p>Python 3.13 adds an experimental JIT compiler for faster execution.</p>
</body>
</html>""",
        encoding="utf-8",
    )
    (site_dir / "source3.html").write_text(
        """<!doctype html>
<html>
<head><title>Source 3: Interactive REPL</title></head>
<body>
  <h1>Colorized Multi-Line REPL</h1>
  <p>Python 3.13 ships an upgraded interactive interpreter with color and history.</p>
</body>
</html>""",
        encoding="utf-8",
    )
    (site_dir / "form.html").write_text(
        """<!doctype html>
<html>
<head><title>Interactive Form Page</title></head>
<body>
  <h1>ZETRO Test Lab</h1>
  <label for="query_box">Search Input</label>
  <input id="query_box" placeholder="Enter query" type="text" />
  <button type="button" onclick="document.getElementById('out').innerText = 'Clicked: ' + document.getElementById('query_box').value;">Apply Filter</button>
  <p id="out">Idle</p>
  <a href="/source1.html">Go to Source 1</a>
  <div style="height: 1600px;">Spacer</div>
  <p id="bottom">Bottom Marker</p>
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


class _MockSummaryRouter:
    """Minimal AIRouter stub returning deterministic summaries for offline tests."""

    active_provider_name = "mock"
    active_model_name = "mock-model"
    active_mode = "mock"

    def resolve_for_query(self, _query: str):
        return type(
            "RouteDecision",
            (),
            {"provider": "mock", "provider_key": "mock", "model": "mock-model", "reason": "test-stub"},
        )()

    def get_provider(self, _key: str | None = None):
        return type(
            "MockProv",
            (),
            {
                "name": "local",
                "model": "mock-model",
                "provider_name": "mock",
                "generate": lambda *args, **kwargs: self.chat(*args, **kwargs),
            },
        )()

    def is_local_provider(self, _key: str | None = None) -> bool:
        return True

    def chat(self, *args, **kwargs) -> ProviderResponse:
        return ProviderResponse(
            content=(
                "Key Python 3.13 changes:\n"
                "1. Experimental free-threaded mode without the GIL.\n"
                "2. Experimental copy-and-patch JIT compiler.\n"
                "3. Upgraded colorized multi-line REPL."
            ),
            provider="mock",
            model="mock-model",
            routing_reason="test-stub",
        )


def test_browser_tools_registered_and_provider_independent() -> None:
    engine = BrowserEngine()
    registry = create_default_registry(browser_engine=engine)
    expected = {
        "browser_open",
        "browser_navigate",
        "browser_new_tab",
        "browser_close_tab",
        "browser_list_tabs",
        "browser_click",
        "browser_type",
        "browser_fill",
        "browser_press_key",
        "browser_scroll",
        "browser_read_page",
        "browser_find_text",
        "browser_extract_links",
        "browser_take_screenshot",
        "browser_go_back",
        "browser_go_forward",
    }
    registered_names = {s.name for s in registry.list_specs()}
    assert expected.issubset(registered_names)

    schemas = registry.to_json_schemas()
    schema_names = {s["function"]["name"] for s in schemas}
    assert expected.issubset(schema_names)


def test_browser_security_url_redaction_and_sensitive_actions() -> None:
    assert validate_browser_url("https://example.com") == "https://example.com"
    assert validate_browser_url("http://127.0.0.1:8080/test") == "http://127.0.0.1:8080/test"

    with pytest.raises(Exception):
        validate_browser_url("javascript:alert(1)")
    with pytest.raises(Exception):
        validate_browser_url("chrome://settings")
    with pytest.raises(Exception):
        validate_browser_url("file:///C:/Users/Deep/.env")

    leaked = "Authorization: Bearer abcdef1234567890 cookie=xyz123 password=secretpass"
    cleaned = redact_browser_secrets(leaked)
    assert "abcdef1234567890" not in cleaned
    assert "xyz123" not in cleaned
    assert "secretpass" not in cleaned

    sens1, _ = is_sensitive_browser_action("browser_click", {"target": "Submit Order"})
    assert sens1 is True
    sens2, _ = is_sensitive_browser_action("browser_click", {"target": "Buy Now"})
    assert sens2 is True
    sens3, _ = is_sensitive_browser_action("browser_press_key", {"key": "Enter"})
    assert sens3 is True
    sens4, _ = is_sensitive_browser_action("browser_click", {"target": "Read More"})
    assert sens4 is False

    assert is_destructive_guess_target("Delete Account") is True
    assert is_destructive_guess_target("Read Documentation") is False


def test_playwright_lifecycle_navigation_tabs_interaction_reading_screenshot(
    local_site: str,
    tmp_path: Path,
) -> None:
    engine = BrowserEngine(default_timeout_ms=10000)
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    try:
        # 1. Open and read form page
        res_open = registry.execute("browser_open", {"url": f"{local_site}/form.html", "headless": True}, perms)
        assert res_open.success is True
        assert res_open.output["title"] == "Interactive Form Page"

        # 2. Fill & type + click button
        res_fill = registry.execute("browser_fill", {"target": "Search Input", "value": "PipBoy"}, perms)
        assert res_fill.success is True
        res_click = registry.execute("browser_click", {"target": "Apply Filter", "role": "button"}, perms)
        assert res_click.success is True

        res_find = registry.execute("browser_find_text", {"query": "Clicked: PipBoy"}, perms)
        assert res_find.success is True
        assert res_find.output["found"] is True

        # 3. Scroll & screenshot
        res_scroll = registry.execute("browser_scroll", {"direction": "bottom"}, perms)
        assert res_scroll.success is True
        shot_path = tmp_path / "form_shot.png"
        res_shot = registry.execute("browser_take_screenshot", {"output_path": str(shot_path)}, perms)
        assert res_shot.success is True
        assert shot_path.is_file() and shot_path.stat().st_size > 0

        # 4. Tabs: new_tab -> list_tabs -> close_tab
        res_new = registry.execute("browser_new_tab", {"url": f"{local_site}/source2.html"}, perms)
        assert res_new.success is True
        res_tabs = registry.execute("browser_list_tabs", {}, perms)
        assert res_tabs.success is True
        assert len(res_tabs.output["tabs"]) == 2
        res_close = registry.execute("browser_close_tab", {}, perms)
        assert res_close.success is True
        res_tabs_after = registry.execute("browser_list_tabs", {}, perms)
        assert len(res_tabs_after.output["tabs"]) == 1

        # 5. Navigate + go_back + go_forward
        res_nav = registry.execute("browser_navigate", {"url": f"{local_site}/source1.html"}, perms)
        assert res_nav.success is True
        assert "Source 1" in res_nav.output["title"]
        res_back = registry.execute("browser_go_back", {}, perms)
        assert res_back.success is True
        res_fwd = registry.execute("browser_go_forward", {}, perms)
        assert res_fwd.success is True
        assert "Source 1" in res_fwd.output["title"]

        # 6. Extract links from search page
        registry.execute("browser_navigate", {"url": f"{local_site}/search.html"}, perms)
        res_links = registry.execute("browser_extract_links", {"max_links": 10}, perms)
        assert res_links.success is True
        assert res_links.output["count"] == 3

        # 7. Navigation failure handled gracefully
        res_bad = registry.execute("browser_navigate", {"url": "http://127.0.0.1:1/unreachable"}, perms)
        assert res_bad.success is False
        assert res_bad.error
    finally:
        engine.close()


def test_sensitive_browser_action_requires_approval_and_supports_cancel(
    local_site: str,
    tmp_path: Path,
) -> None:
    engine = BrowserEngine(default_timeout_ms=10000)
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tasks = TaskManager(db_path=tmp_path / "tasks.db")
    resolver = SmartPathResolver(permission_manager=perms)
    executor = TaskExecutionEngine(
        router=_MockSummaryRouter(),  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
        task_manager=tasks,
        path_resolver=resolver,
    )
    cancel_evt = threading.Event()
    approval_seen = threading.Event()

    def _on_approval(tid: str) -> None:
        approval_seen.set()
        cancel_evt.set()

    plan = TaskPlan(
        task_id="sens-test-1",
        original_request="Click Submit Order",
        objective="Test sensitive browser approval gate",
        steps=[
            PlanStep(
                step_id=1,
                title="Open form",
                operation_type="BROWSER_TASK",
                tool_name="browser_open",
                arguments={"url": f"{local_site}/form.html", "headless": True},
                dependencies=[],
                expected_result="Opened",
                retry_policy=RetryPolicy(max_retries=0),
                verification=VerificationSpec(kind="tool_success"),
            ),
            PlanStep(
                step_id=2,
                title="Click Submit Order",
                operation_type="BROWSER_TASK",
                tool_name="browser_click",
                arguments={"target": "Submit Order"},
                dependencies=[1],
                expected_result="Requires approval",
                retry_policy=RetryPolicy(max_retries=0),
                verification=VerificationSpec(kind="tool_success"),
            ),
        ],
    )
    try:
        rec, _ = tasks.create_task("Test sensitive gate", plan.original_request)
        plan.task_id = rec.id
        outcome = executor.execute_plan(
            task_id=rec.id,
            plan=plan,
            cancel_event=cancel_evt,
            on_approval_requested=_on_approval,
        )
        assert approval_seen.is_set()
        assert outcome.status == TaskStatus.CANCELLED
    finally:
        engine.close()


def test_sequential_multi_step_web_research_saves_report_in_documents(
    local_site: str,
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "Documents"
    docs_dir.mkdir(parents=True, exist_ok=True)
    engine = BrowserEngine(default_timeout_ms=10000)
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path, docs_dir), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tasks = TaskManager(db_path=tmp_path / "research.db")
    resolver = SmartPathResolver(
        permission_manager=perms,
        user_folders_fn=lambda: {"documents": docs_dir, "downloads": tmp_path},
    )
    mock_router = _MockSummaryRouter()

    planner = TaskPlanner(
        router=mock_router,  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
        path_resolver=resolver,
    )
    executor = TaskExecutionEngine(
        router=mock_router,  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
        task_manager=tasks,
        path_resolver=resolver,
    )

    prompt = (
        f"Search for the latest Python 3.13 features at {local_site}/search.html, "
        "visit three reliable sources, summarize the important changes, and save the report in Documents/python313_report.txt."
    )
    try:
        rec, _ = tasks.create_task("Web research", prompt)
        plan_out = planner.create_plan(request_text=prompt, task_id=rec.id)
        assert plan_out.plan is not None
        assert len(plan_out.plan.steps) >= 10

        outcome = executor.execute_plan(task_id=rec.id, plan=plan_out.plan)
        assert outcome.status == TaskStatus.COMPLETED, f"Expected COMPLETED, got {outcome.status}: {outcome.error}"

        report_file = docs_dir / "python313_report.txt"
        assert report_file.is_file()
        report_text = report_file.read_text(encoding="utf-8")
        assert "Python 3.13" in report_text
        assert f"{local_site}/source1.html" in report_text
        assert f"{local_site}/source2.html" in report_text
        assert f"{local_site}/source3.html" in report_text
    finally:
        engine.close()


def test_browser_screen_gui_widget(qapp, tmp_path: Path) -> None:
    from interface.browser_screen import BrowserScreen

    engine = BrowserEngine()
    screen = BrowserScreen(browser_engine=engine)
    screen.refresh_from_engine()
    assert "OFFLINE" in screen.session_label.text()
    assert "HEADLESS" in screen.session_label.text()

    screen.headless_chk.setChecked(False)
    screen.refresh_from_engine()
    assert "VISIBLE" in screen.session_label.text()
    screen.close()
