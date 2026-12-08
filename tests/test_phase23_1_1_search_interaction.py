"""Phase 23.1.1 tests: Browser search interaction, YouTube-style DOM discovery,
visibility/ambiguity checks, recovery, defensive None args, and sequential execution."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from browser.controller import BrowserController
from browser.engine import BrowserEngine, BrowserError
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
def dom_fixtures(tmp_path: Path):
    site = tmp_path / "dom"
    site.mkdir()

    # 1. YouTube-like page: hidden dummy #search + visible ytd-searchbox input[name="search_query"]
    (site / "youtube.html").write_text(
        """<!doctype html>
<html>
<head><title>YouTube Mock</title></head>
<body>
  <input id="search" type="text" style="display:none" aria-label="Hidden Search" />
  <form action="/yt_results.html" method="get">
    <ytd-searchbox>
      <input name="search_query" type="text" role="combobox" aria-label="Search YouTube" placeholder="Search" />
    </ytd-searchbox>
    <button type="submit">Search</button>
  </form>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "yt_results.html").write_text(
        """<!doctype html>
<html>
<head><title>Python tutorials for beginners - YouTube</title></head>
<body>
  <h1>Results</h1>
  <a id="video-title" href="/watch?v=1">Python Full Course for Beginners</a>
  <a id="video-title-2" href="/watch?v=2">Learn Python in 4 Hours</a>
  <a id="video-title-3" href="/watch?v=3">Python Tutorial - Absolute Beginners</a>
</body>
</html>""",
        encoding="utf-8",
    )
    # 2. Aria-label / placeholder / ID / hidden / multi-input pages
    (site / "variants.html").write_text(
        """<!doctype html>
<html>
<head><title>Input Variants</title></head>
<body>
  <input type="text" aria-label="Aria Search Box" value="old value" />
  <input type="text" placeholder="Placeholder Box" />
  <input id="custom_id" type="text" />
  <input id="hidden_only" type="text" style="display:none" aria-label="Secret Hidden" />
  <button type="button" onclick="document.getElementById('custom_id').focus()">Focus Custom</button>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "ambiguous.html").write_text(
        """<!doctype html>
<html>
<head><title>Ambiguous Inputs</title></head>
<body>
  <input type="text" aria-label="Filter" />
  <input type="text" aria-label="Filter" />
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "delayed.html").write_text(
        """<!doctype html>
<html>
<head><title>Delayed Input</title></head>
<body>
  <div id="mount"></div>
  <script>
    setTimeout(() => {
      const inp = document.createElement('input');
      inp.type = 'text';
      inp.setAttribute('aria-label', 'Delayed Search');
      document.getElementById('mount').appendChild(inp);
    }, 250);
  </script>
</body>
</html>""",
        encoding="utf-8",
    )

    handler = partial(_QuietHandler, directory=str(site))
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


def test_open_navigate_and_youtube_search_discovery(dom_fixtures: str) -> None:
    ctrl = BrowserController(BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast"))
    try:
        ctrl.open_browser(visible=False)
        nav = ctrl.navigate(f"{dom_fixtures}/youtube.html")
        assert "YouTube Mock" in nav["title"]

        insp = ctrl.inspect_page()
        assert insp["search_selector"] == 'input[name="search_query"]'
        assert len(insp["search_candidates"]) == 1  # hidden #search was rejected!

        # Generic "Search" still finds the visible YouTube search input
        ctrl.click_element_by_role("combobox", "Search YouTube")
        ctrl.type_text("Python tutorials for beginners")
        ctrl.press_key("Enter")
        assert "yt_results.html" in ctrl.get_current_url()
        links = ctrl.extract_links()["links"]
        assert len(links) == 3
        assert "Python Full Course for Beginners" in links[0]["text"]
    finally:
        ctrl.close_browser()


def test_locators_aria_placeholder_id_hidden_and_ambiguous(dom_fixtures: str) -> None:
    ctrl = BrowserController(BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast"))
    try:
        ctrl.open_browser(url=f"{dom_fixtures}/variants.html", visible=False)

        # browser_fill replaces existing value via aria-label
        ctrl.fill_input_by_label("Aria Search Box", "new text")
        val = ctrl.engine._run_on_worker(
            lambda: ctrl.engine._active_page_sync().locator('[aria-label="Aria Search Box"]').input_value()
        )
        assert val == "new text"

        # Placeholder + ID selector + click followed by browser_type without target
        ctrl.engine.fill("Placeholder Box", "ph-ok")
        ctrl.click_element_by_text("Focus Custom")
        ctrl.type_text("typed-into-focused")
        id_val = ctrl.engine._run_on_worker(
            lambda: ctrl.engine._active_page_sync().locator("#custom_id").input_value()
        )
        assert id_val == "typed-into-focused"

        # Hidden input must be rejected
        with pytest.raises(BrowserError):
            ctrl.fill_input_by_label("Secret Hidden", "nope")

        # Ambiguous multiple visible matching inputs must raise Ambiguous error
        ctrl.navigate(f"{dom_fixtures}/ambiguous.html")
        with pytest.raises(BrowserError, match="Ambiguous element"):
            ctrl.fill_input_by_label("Filter", "val")
    finally:
        ctrl.close_browser()


def test_element_recovery_for_delayed_dynamic_input(dom_fixtures: str) -> None:
    ctrl = BrowserController(BrowserEngine(headless=True, pointer_enabled=False))
    try:
        ctrl.open_browser(url=f"{dom_fixtures}/delayed.html", visible=False)
        # First attempt triggers recovery wait + retry until Delayed Search mounts
        res = ctrl.fill_input_by_label("Delayed Search", "recovered!")
        assert res["filled"] == "Delayed Search"
    finally:
        ctrl.close_browser()


def test_browser_type_without_focused_input_and_none_optional_args(
    dom_fixtures: str,
    tmp_path: Path,
) -> None:
    engine = BrowserEngine(headless=True)
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    try:
        # Optional None arguments do NOT raise AttributeError ('NoneType' has no attribute 'strip')
        r_open = registry.execute("browser_open", {"url": f"{dom_fixtures}/ambiguous.html", "headless": True}, perms)
        assert r_open.success is True
        r_type_unfocused = registry.execute("browser_type", {"text": "hello", "target": None}, perms)
        assert r_type_unfocused.success is False
        assert "No focused input element" in (r_type_unfocused.error or "")

        # Missing required argument returns structured validation error
        r_missing = registry.execute("browser_navigate", {}, perms)
        assert r_missing.success is False
        assert "Missing required argument" in (r_missing.error or "")
    finally:
        engine.close()


def test_multi_step_youtube_search_sequence(dom_fixtures: str, tmp_path: Path) -> None:
    engine = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast")
    registry = create_default_registry(browser_engine=engine)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tasks = TaskManager(db_path=tmp_path / "yt.db")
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

    prompt = "Open YouTube and search for Python tutorials for beginners. Wait for the results and tell me the first three visible video titles."
    try:
        rec, _ = tasks.create_task("YouTube search", prompt)
        plan_out = planner.create_plan(task_id=rec.id, request_text=prompt)
        assert plan_out.plan is not None
        assert [s.tool_name for s in plan_out.plan.steps] == [
            "browser_open",
            "browser_read_page",
            "browser_inspect",
            "browser_click",
            "browser_type",
            "browser_press_key",
            "browser_read_page",
            "browser_extract_links",
        ]

        plan = plan_out.plan
        plan.steps[0].arguments = {"url": f"{dom_fixtures}/youtube.html", "headless": True}

        def _auto_approve(tid: str) -> None:
            for app in tasks.list_approvals(tid):
                if getattr(app, "approved", None) is None:
                    tasks.resolve_approval(app.id, True)
                    executor.approval_coordinator.resolve(app.id, True)

        outcome = executor.execute_plan(task_id=rec.id, plan=plan, on_approval_requested=_auto_approve)
        assert outcome.status == TaskStatus.COMPLETED, f"Expected COMPLETED, got {outcome.status}: {outcome.error}"
        assert "yt_results.html" in engine.get_current_url()
        links = engine.extract_links()["links"]
        assert len(links) == 3
    finally:
        engine.close()
