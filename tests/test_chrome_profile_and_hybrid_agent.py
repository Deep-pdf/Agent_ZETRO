"""Tests for Chrome Profile Adapter (Soumodeep Santra), ZETRO Agent Pointer Glide,
and Hybrid Vision + DOM Browser Agent Loop."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from browser.adapters import (
    BrowserAdapterError,
    ChromeProfileAdapter,
    detect_available_adapters,
    find_chrome_profile,
    get_browser_adapter,
)
from browser.engine import BrowserEngine
from browser.visual_reasoner import VisualReasoningEngine, run_visual_step_loop
from config.config_manager import ConfigManager
from providers.base_provider import ProviderResponse
from security.permissions import PermissionManager, PermissionMode
from tasks.planner import TaskPlanner
from tools.builtin_tools import create_default_registry


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def hybrid_site(tmp_path: Path):
    site = tmp_path / "hybrid_site"
    site.mkdir()
    (site / "index.html").write_text(
        """<!doctype html>
<html>
<head><title>Hybrid Agent Lab</title></head>
<body style="margin:0; padding:40px; font-family:sans-serif;">
  <h1>Hybrid Vision + DOM Lab</h1>
  <form action="/results.html" method="get" style="margin-top:20px;">
    <input id="search_box" name="q" type="text" placeholder="Search items..." style="width:240px;height:36px;" />
    <button id="submit_btn" type="submit" style="width:100px;height:36px;">Search</button>
  </form>
  <button id="hover_btn" type="button" style="margin-top:20px;width:160px;height:44px;"
    onclick="document.getElementById('state').innerText='CLICKED_OK'">Click Me</button>
  <p id="state">IDLE</p>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "results.html").write_text(
        """<!doctype html><html><head><title>Hybrid Results</title></head><body><h1>Search Complete</h1></body></html>""",
        encoding="utf-8",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(site)))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}/index.html"
    finally:
        server.shutdown()
        server.server_close()


def test_find_chrome_profile_from_mock_local_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    user_data = tmp_path / "AppData" / "Local" / "Google" / "Chrome" / "User Data"
    user_data.mkdir(parents=True)
    local_state = {
        "profile": {
            "info_cache": {
                "Default": {
                    "name": "Personal",
                    "user_name": "other@example.com",
                    "gaia_name": "Other User",
                },
                "Profile 2": {
                    "name": "Soumodeep",
                    "user_name": "soumodeepsantra5@gmail.com",
                    "gaia_name": "Soumodeep Santra",
                },
            }
        }
    }
    (user_data / "Local State").write_text(json.dumps(local_state), encoding="utf-8")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    found_user_data, found_profile = find_chrome_profile("soumodeepsantra5@gmail.com")
    assert Path(found_user_data) == user_data
    assert found_profile == "Profile 2"


def test_chrome_profile_adapter_registered_and_config_defaults(tmp_path: Path) -> None:
    adapter = get_browser_adapter("chrome_profile")
    assert isinstance(adapter, ChromeProfileAdapter)
    assert adapter.adapter_id == "chrome_profile"

    cfg = ConfigManager(config_path=tmp_path / "cfg.json", use_keyring=False)
    bcfg = cfg.to_browser_settings()
    assert bcfg.selected_browser == "chrome_profile"
    assert bcfg.profile_dir == "Profile 2"
    assert bcfg.default_browser_session == "persistent"


def test_chrome_profile_adapter_raises_actionable_error_when_locked_without_cdp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    user_data = tmp_path / "User Data"
    (user_data / "Profile 2").mkdir(parents=True)
    adapter = ChromeProfileAdapter()
    monkeypatch.setattr("browser.adapters.find_chrome_profile", lambda *_a, **_kw: (str(user_data), "Profile 2"))
    monkeypatch.setattr(adapter, "_cdp_ready", lambda port=9222: False)

    class _FakeSubprocess:
        DEVNULL = -3

        @staticmethod
        def Popen(*args, **kwargs):
            return SimpleNamespace(poll=lambda: 0, returncode=0)

    monkeypatch.setattr("browser.adapters.subprocess", _FakeSubprocess)
    monkeypatch.setattr("browser.adapters.time.sleep", lambda _s: None)
    monkeypatch.setattr("browser.adapters._find_system_binary", lambda _cands: "chrome.exe")

    with pytest.raises(BrowserAdapterError) as exc:
        adapter.launch(pw=None, headless=False, profile_dir="Profile 2")
    msg = str(exc.value)
    assert "9222" in msg
    assert "Chrome" in msg


def test_zetro_pointer_overlay_and_smooth_hover_glide(hybrid_site: str) -> None:
    engine = BrowserEngine(browser_type="chromium", headless=True, pointer_enabled=True, pointer_speed="fast")
    try:
        res = engine.open(url=hybrid_site, headless=True)
        assert res["running"] is True

        click_res = engine.click("#hover_btn")
        assert click_res["clicked"]
        assert engine.status_snapshot().pointer_enabled is True

        overlay = engine._run_on_worker(
            lambda: engine._active_page_sync().evaluate(
                """() => {
                    const root = document.getElementById('zetro-agent-pointer-root');
                    const badge = document.querySelector('#zetro-agent-pointer-root .zetro-ptr-badge');
                    const dots = document.querySelectorAll('#zetro-agent-pointer-root .zetro-ptr-trail-dot');
                    return {
                        exists: !!root,
                        badgeText: badge ? badge.innerText : '',
                        trailCount: dots.length,
                        stateText: document.getElementById('state').innerText,
                    };
                }"""
            )
        )
        assert overlay["exists"] is True
        assert overlay["badgeText"] in ("READY", "ZETRO AGENT", "HOVER", "CLICK") or "ZETRO" in overlay["badgeText"]
        assert overlay["trailCount"] == 5
        assert overlay["stateText"] == "CLICKED_OK"
    finally:
        engine.close()


def test_task_planner_routes_general_browser_task_to_hybrid_agent(tmp_path: Path) -> None:
    registry = create_default_registry()
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    planner = TaskPlanner(
        router=SimpleNamespace(
            resolve_for_query=lambda _q: SimpleNamespace(
                provider_key="gemini", mode="online", model="gemini-2.5-flash", reason="test"
            ),
            get_provider=lambda _k: SimpleNamespace(model="gemini-2.5-flash"),
        ),  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
    )
    planned = planner.create_plan(
        task_id="task_hybrid_1",
        request_text="Open my browser and check unread messages in Gmail",
        allow_model_planning=False,
    )
    assert planned.plan is not None
    tool_names = [s.tool_name for s in planned.plan.steps]
    assert tool_names == ["browser_open", "browser_hybrid_agent"]
    assert planned.plan.steps[0].arguments.get("url") == "https://mail.google.com"
    assert planned.plan.steps[0].arguments.get("headless") is False
    assert "Gmail" in planned.plan.steps[1].arguments.get("objective", "")


def test_task_planner_uses_model_to_decompose_general_browser_tasks(tmp_path: Path) -> None:
    registry = create_default_registry()
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    model_called = False

    class _DecomposeProvider:
        model = "gemini-2.5-flash"

        def generate(self, messages, **kwargs):
            nonlocal model_called
            model_called = True
            return ProviderResponse(
                content=json.dumps(
                    {
                        "objective": "Check unread Gmail messages",
                        "steps": [
                            {
                                "step_id": 1,
                                "title": "Open Gmail",
                                "operation_type": "BROWSER_TASK",
                                "tool_name": "browser_open",
                                "arguments": {"url": "https://mail.google.com", "headless": False},
                                "dependencies": [],
                                "expected_result": "Gmail opened",
                                "verification": {"kind": "tool_success"},
                            },
                            {
                                "step_id": 2,
                                "title": "Inspect inbox",
                                "operation_type": "BROWSER_TASK",
                                "tool_name": "browser_inspect",
                                "arguments": {},
                                "dependencies": [1],
                                "expected_result": "Inbox elements detected",
                                "verification": {"kind": "tool_success"},
                            },
                            {
                                "step_id": 3,
                                "title": "Read unread emails",
                                "operation_type": "BROWSER_TASK",
                                "tool_name": "browser_read_page",
                                "arguments": {"max_chars": 4000},
                                "dependencies": [2],
                                "expected_result": "Unread messages read",
                                "verification": {"kind": "tool_success"},
                            },
                        ],
                    }
                ),
                provider="gemini",
                model="gemini-2.5-flash",
            )

    planner = TaskPlanner(
        router=SimpleNamespace(
            resolve_for_query=lambda _q: SimpleNamespace(
                provider_key="gemini", mode="online", model="gemini-2.5-flash", reason="test"
            ),
            get_provider=lambda _k=None: _DecomposeProvider(),
        ),  # type: ignore[arg-type]
        tool_registry=registry,
        permission_manager=perms,
    )
    planned = planner.create_plan(
        task_id="task_decomp_1",
        request_text="Open my browser and check unread messages in Gmail",
        allow_model_planning=True,
    )
    assert model_called is True
    assert planned.plan is not None
    assert [s.tool_name for s in planned.plan.steps] == [
        "browser_open",
        "browser_inspect",
        "browser_read_page",
    ]


def test_hybrid_vision_dom_loop_receives_screenshot_and_dom_and_executes(hybrid_site: str) -> None:
    observed_calls: list[dict] = []

    class _FakeVisionProvider:
        _api_key = "test-key"
        model = "fake-vision-1"

        def supports_vision(self) -> bool:
            return True

        def generate(self, messages, **kwargs):
            last_msg = messages[-1]
            has_image = bool(getattr(last_msg, "images", None))
            content = getattr(last_msg, "content", "")
            has_dom = "#search_box" in content or "Search items" in content
            observed_calls.append({"has_image": has_image, "has_dom": has_dom})

            step_idx = len(observed_calls)
            if step_idx == 1:
                payload = {
                    "observation_summary": "Search input box is visible on Hybrid Agent Lab.",
                    "identified_target": "Search items input",
                    "target_type": "input",
                    "visible_text": "Search items...",
                    "dom_selector": "#search_box",
                    "center_coordinates": [0.12, 0.14],
                    "confidence": 0.95,
                    "intended_action": "TYPE",
                    "text_to_type": "zetro hybrid",
                    "reason": "Type query into search input",
                    "expected_result": "Query entered in #search_box",
                    "needs_reobserve": True,
                }
            elif step_idx == 2:
                payload = {
                    "observation_summary": "Search submit button is visible.",
                    "identified_target": "Search button",
                    "target_type": "button",
                    "visible_text": "Search",
                    "dom_selector": "#submit_btn",
                    "center_coordinates": [0.28, 0.14],
                    "confidence": 0.96,
                    "intended_action": "CLICK",
                    "reason": "Submit the search form",
                    "expected_result": "Navigates to Hybrid Results",
                    "needs_reobserve": True,
                }
            else:
                payload = {
                    "observation_summary": "Hybrid Results page is loaded.",
                    "identified_target": "Results heading",
                    "target_type": "text",
                    "visible_text": "Search Complete",
                    "center_coordinates": [0.5, 0.2],
                    "confidence": 0.99,
                    "intended_action": "DONE",
                    "reason": "Search Complete page is visible",
                    "expected_result": "Task finished",
                    "needs_reobserve": False,
                }
            return ProviderResponse(
                content=json.dumps(payload),
                provider="gemini",
                model="fake-vision-1",
            )

    engine = BrowserEngine(browser_type="chromium", headless=True, pointer_enabled=True, pointer_speed="fast")
    try:
        assert engine.open(url=hybrid_site, headless=True)["running"] is True
        router = SimpleNamespace(get_provider=lambda _k: _FakeVisionProvider())
        reasoner = VisualReasoningEngine(router, engine.screenshot_engine, confidence_threshold=0.55)
        result = run_visual_step_loop(
            engine=engine,
            reasoner=reasoner,
            task_objective="Search for zetro hybrid and verify results page",
            max_iterations=5,
        )
        assert result["status"] == "COMPLETED"
        assert len(result["steps"]) >= 2
        assert len(observed_calls) >= 2
        assert all(c["has_image"] for c in observed_calls)
        assert observed_calls[0]["has_dom"] is True
        title = engine._run_on_worker(lambda: engine._active_page_sync().title())
        assert title == "Hybrid Results"
    finally:
        engine.close()


def test_hybrid_loop_supports_navigate_and_dom_selector_fallback(hybrid_site: str) -> None:
    calls = 0
    results_url = hybrid_site.replace("index.html", "results.html")

    class _NavAndFallbackProv:
        _api_key = "test-key"
        model = "fake-vision-nav"

        def supports_vision(self) -> bool:
            return True

        def generate(self, messages, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                payload = {
                    "observation_summary": "Blank page is currently open.",
                    "identified_target": "",
                    "target_type": "none",
                    "confidence": 0.95,
                    "intended_action": "NAVIGATE",
                    "action_text": hybrid_site,
                    "reason": "Navigate to target site from blank page",
                    "needs_reobserve": True,
                }
            elif calls == 2:
                payload = {
                    "observation_summary": "Click Me button visible.",
                    "identified_target": "",
                    "dom_selector": "#hover_btn",
                    "center_coordinates": [0.2, 0.3],
                    "confidence": 0.92,
                    "intended_action": "CLICK",
                    "reason": "Click button using dom_selector fallback for identified_target",
                    "needs_reobserve": True,
                }
            elif calls == 3:
                payload = {
                    "observation_summary": "Navigate to results",
                    "identified_target": "",
                    "confidence": 0.95,
                    "intended_action": "NAVIGATE",
                    "action_text": results_url,
                    "reason": "Open results page",
                    "needs_reobserve": True,
                }
            else:
                payload = {
                    "observation_summary": "Hybrid Results loaded.",
                    "identified_target": "",
                    "confidence": 0.99,
                    "intended_action": "DONE",
                    "reason": "Done",
                    "needs_reobserve": False,
                }
            return ProviderResponse(content=json.dumps(payload), provider="gemini", model="fake-vision-nav")

    engine = BrowserEngine(browser_type="chromium", headless=True, pointer_enabled=True, pointer_speed="fast")
    try:
        assert engine.open(url="", headless=True)["running"] is True
        router = SimpleNamespace(get_provider=lambda _k: _NavAndFallbackProv())
        reasoner = VisualReasoningEngine(router, engine.screenshot_engine, confidence_threshold=0.55)
        res = run_visual_step_loop(
            engine=engine,
            reasoner=reasoner,
            task_objective="Open site, click button, go to results",
            max_iterations=6,
        )
        assert res["status"] == "COMPLETED"
        title = engine._run_on_worker(lambda: engine._active_page_sync().title())
        assert title == "Hybrid Results"
    finally:
        engine.close()
