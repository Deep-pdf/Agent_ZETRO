"""Phase 24.1 regression tests (A-J): Argument validation, URL propagation,
generic media playback & verification, infinite-loop prevention, vision capability
honesty, cancellation, and multi-engine compatibility (Chromium & Firefox)."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time

import pytest

from browser.engine import BrowserEngine
from browser.vision import get_vision_capabilities
from providers.base_provider import ProviderResponse
from security.path_resolver import SmartPathResolver
from security.permissions import PermissionManager, PermissionMode
from tasks.executor import TaskExecutionEngine
from tasks.manager import TaskManager
from tasks.models import PlanStep, RetryPolicy, TaskPlan, TaskStatus, VerificationSpec
from tools.builtin_tools import create_default_registry


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def media_and_search_site(tmp_path: Path):
    site = tmp_path / "p24"
    site.mkdir()

    # Search results page with an ad link first, then real playable result
    (site / "results.html").write_text(
        """<!doctype html>
<html>
<head><title>Search Results</title></head>
<body>
  <header><a href="/home">Home</a></header>
  <div data-ad="true"><a href="/ad_promo.html">Sponsored Ad</a></div>
  <div class="results">
    <a href="/player.html">First Real Video Result</a>
    <a href="/other.html">Second Result</a>
  </div>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "empty_results.html").write_text(
        """<!doctype html><html><head><title>Empty</title></head><body><p>No results</p></body></html>""",
        encoding="utf-8",
    )

    # Generic HTML5 video page using Canvas.captureStream() so playback works offline without external media files!
    (site / "player.html").write_text(
        """<!doctype html>
<html>
<head><title>Media Player Page</title></head>
<body>
  <canvas id="c" width="160" height="90"></canvas>
  <video id="vid" width="320" height="180" muted playsinline></video>
  <button type="button" aria-label="Play Video" onclick="document.getElementById('vid').play()">Play</button>
  <script>
    const c = document.getElementById('c');
    const ctx = c.getContext('2d');
    let frame = 0;
    setInterval(() => {
      ctx.fillStyle = frame++ % 2 ? '#228833' : '#114488';
      ctx.fillRect(0, 0, 160, 90);
    }, 50);
    const stream = c.captureStream(15);
    const vid = document.getElementById('vid');
    vid.srcObject = stream;
  </script>
</body>
</html>""",
        encoding="utf-8",
    )

    # Broken/unplayable video page for bounded timeout test (F)
    (site / "broken_player.html").write_text(
        """<!doctype html>
<html>
<head><title>Broken Media Page</title></head>
<body>
  <video id="vid" width="320" height="180" muted></video>
</body>
</html>""",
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


class _StubRouter:
    active_provider_name = "mock"
    active_model_name = "mock-model"
    active_mode = "mock"

    def resolve_for_query(self, _q: str):
        return type("D", (), {"provider": "mock", "provider_key": "mock", "model": "mock-model", "reason": "test"})()

    def get_provider(self, _k: str | None = None):
        return type(
            "P",
            (),
            {"name": "local", "model": "mock-model", "generate": lambda *a, **kw: ProviderResponse(content="ok", provider="mock", model="mock-model", routing_reason="test")},
        )()


# Test A: Empty URL rejected before browser invocation
def test_a_empty_url_rejected_before_browser(tmp_path: Path) -> None:
    eng = BrowserEngine(headless=True)
    reg = create_default_registry(browser_engine=eng)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    res = reg.execute("browser_navigate", {"url": "   "}, perms)
    assert res.success is False
    assert "cannot be empty" in (res.error or "").lower()
    assert eng.status_snapshot().running is False  # Browser was never even launched!


# Test B & C & D & E & J: Link propagation (excluding ads), open result, play & verify playback across Chromium & Firefox
@pytest.mark.parametrize("browser_type", ["chromium", "firefox"])
def test_b_c_d_e_j_link_propagation_and_verified_playback(
    media_and_search_site: str,
    tmp_path: Path,
    browser_type: str,
) -> None:
    eng = BrowserEngine(headless=True, browser_type=browser_type, pointer_enabled=True, pointer_speed="fast")
    reg = create_default_registry(browser_engine=eng)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tm = TaskManager(db_path=tmp_path / f"p24_{browser_type}.db")
    ex = TaskExecutionEngine(
        router=_StubRouter(),  # type: ignore[arg-type]
        tool_registry=reg,
        permission_manager=perms,
        task_manager=tm,
        path_resolver=SmartPathResolver(permission_manager=perms),
    )

    plan = TaskPlan(
        task_id="tmp",
        original_request="Extract results, open first suitable result, and play video",
        objective="Test propagation and verified playback",
        steps=[
            PlanStep(step_id=1, title="Open results", operation_type="BROWSER_TASK", tool_name="browser_open", arguments={"url": f"{media_and_search_site}/results.html", "headless": True}),
            PlanStep(step_id=2, title="Extract links", operation_type="BROWSER_TASK", tool_name="browser_extract_links", arguments={"max_links": 10}, dependencies=[1]),
            PlanStep(step_id=3, title="Open first non-ad result", operation_type="BROWSER_TASK", tool_name="browser_navigate", arguments={"url": "{{step_2.first_result_link}}"}, dependencies=[2]),
            PlanStep(step_id=4, title="Play media and verify", operation_type="BROWSER_TASK", tool_name="browser_play_media", arguments={"timeout_ms": 4000}, dependencies=[3]),
            PlanStep(step_id=5, title="Verify already-playing is not re-clicked", operation_type="BROWSER_TASK", tool_name="browser_play_media", arguments={"timeout_ms": 2000}, dependencies=[4]),
        ],
    )
    try:
        rec, _ = tm.create_task("Playback", plan.original_request)
        plan.task_id = rec.id
        out = ex.execute_plan(task_id=rec.id, plan=plan)
        assert out.status == TaskStatus.COMPLETED, f"{browser_type} failed: {out.error}"
        assert "player.html" in eng.get_current_url()
        # Step 5 must report already_playing=True
        step5_out = plan.context["step_outputs"]["5"]
        assert step5_out["already_playing"] is True
        assert step5_out["verified"] is True
    finally:
        eng.close()


# Test B2: Missing link reference must NOT silently pass "" to browser_navigate
def test_b2_missing_link_ref_aborts_cleanly_without_empty_navigate(
    media_and_search_site: str,
    tmp_path: Path,
) -> None:
    eng = BrowserEngine(headless=True)
    reg = create_default_registry(browser_engine=eng)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tm = TaskManager(db_path=tmp_path / "missing_ref.db")
    ex = TaskExecutionEngine(
        router=_StubRouter(),  # type: ignore[arg-type]
        tool_registry=reg,
        permission_manager=perms,
        task_manager=tm,
        path_resolver=SmartPathResolver(permission_manager=perms),
    )
    plan = TaskPlan(
        task_id="tmp",
        original_request="Open empty results then navigate",
        objective="Verify strict placeholder rejection",
        steps=[
            PlanStep(step_id=1, title="Open empty", operation_type="BROWSER_TASK", tool_name="browser_open", arguments={"url": f"{media_and_search_site}/empty_results.html", "headless": True}),
            PlanStep(step_id=2, title="Extract links", operation_type="BROWSER_TASK", tool_name="browser_extract_links", arguments={"max_links": 10}, dependencies=[1]),
            PlanStep(step_id=3, title="Navigate", operation_type="BROWSER_TASK", tool_name="browser_navigate", arguments={"url": "{{step_2.first_result_link}}"}, dependencies=[2]),
        ],
    )
    try:
        rec, _ = tm.create_task("EmptyRef", plan.original_request)
        plan.task_id = rec.id
        out = ex.execute_plan(task_id=rec.id, plan=plan)
        assert out.status == TaskStatus.PARTIALLY_COMPLETED
        assert "Missing resolved output reference(s): step_2.first_result_link" in out.error
    finally:
        eng.close()


# Test F: Playback never starts -> bounded timeout and FAILED/PARTIAL status, never infinite RUNNING
def test_f_unplayable_media_times_out_cleanly(media_and_search_site: str, tmp_path: Path) -> None:
    eng = BrowserEngine(headless=True)
    reg = create_default_registry(browser_engine=eng)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tm = TaskManager(db_path=tmp_path / "broken_media.db")
    ex = TaskExecutionEngine(
        router=_StubRouter(),  # type: ignore[arg-type]
        tool_registry=reg,
        permission_manager=perms,
        task_manager=tm,
        path_resolver=SmartPathResolver(permission_manager=perms),
    )
    plan = TaskPlan(
        task_id="tmp",
        original_request="Play broken video",
        objective="Bounded media failure",
        steps=[
            PlanStep(step_id=1, title="Open broken", operation_type="BROWSER_TASK", tool_name="browser_open", arguments={"url": f"{media_and_search_site}/broken_player.html", "headless": True}),
            PlanStep(step_id=2, title="Play media", operation_type="BROWSER_TASK", tool_name="browser_play_media", arguments={"timeout_ms": 1100}, dependencies=[1], retry_policy=RetryPolicy(max_retries=0)),
        ],
    )
    try:
        rec, _ = tm.create_task("BrokenMedia", plan.original_request)
        plan.task_id = rec.id
        t0 = time.monotonic()
        out = ex.execute_plan(task_id=rec.id, plan=plan)
        elapsed = time.monotonic() - t0
        assert elapsed < 15.0
        assert out.status in {TaskStatus.FAILED, TaskStatus.PARTIALLY_COMPLETED}
        assert "failed to start" in out.error.lower() or "timeout" in out.error.lower()
        assert tm.get_task(rec.id).status != TaskStatus.RUNNING
    finally:
        eng.close()


# Test H: Vision unavailable -> honest capability error, no false success
def test_h_vision_disabled_reports_honest_error(media_and_search_site: str) -> None:
    caps = get_vision_capabilities()
    assert "vision_available" in caps and "ocr_engine" in caps

    eng = BrowserEngine(headless=True, vision_enabled=False)
    try:
        eng.open(headless=True, url=f"{media_and_search_site}/results.html")
        with pytest.raises(Exception, match="vision_enabled is disabled"):
            eng.observe_page(include_vision=True)
    finally:
        eng.close()


# Test I: STOP during multi-step browser task -> stops promptly
def test_i_stop_cancels_promptly(media_and_search_site: str, tmp_path: Path) -> None:
    eng = BrowserEngine(headless=True)
    reg = create_default_registry(browser_engine=eng)
    perms = PermissionManager(allowed_dirs=(tmp_path,), mode=PermissionMode.FULL_CONTROL, base_dir=tmp_path)
    tm = TaskManager(db_path=tmp_path / "cancel_p24.db")
    ex = TaskExecutionEngine(
        router=_StubRouter(),  # type: ignore[arg-type]
        tool_registry=reg,
        permission_manager=perms,
        task_manager=tm,
        path_resolver=SmartPathResolver(permission_manager=perms),
    )
    cancel_evt = threading.Event()
    plan = TaskPlan(
        task_id="tmp",
        original_request="Multi step cancel test",
        objective="Cancel cleanly",
        steps=[
            PlanStep(step_id=1, title="Open", operation_type="BROWSER_TASK", tool_name="browser_open", arguments={"url": f"{media_and_search_site}/results.html", "headless": True}),
            PlanStep(step_id=2, title="Read", operation_type="BROWSER_TASK", tool_name="browser_read_page", arguments={}, dependencies=[1]),
        ],
    )
    try:
        rec, _ = tm.create_task("CancelTest", plan.original_request)
        plan.task_id = rec.id
        cancel_evt.set()
        out = ex.execute_plan(task_id=rec.id, plan=plan, cancel_event=cancel_evt)
        assert out.status == TaskStatus.CANCELLED
        assert tm.get_task(rec.id).status == TaskStatus.CANCELLED
    finally:
        eng.close()
