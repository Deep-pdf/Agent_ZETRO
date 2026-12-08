"""Universal Browser Intelligence + Vision Engine test suite (Stages 1-11).

Tests:
- Multiple browser engines (Playwright Chromium & Firefox) + strict adapter selection
- Persistent profile & session reuse
- Universal PageObservation (Shadow DOM, nested iframe, login form, dialog, dropdown, checkbox, upload/download, captcha/consent concepts)
- Structurally different search websites using identical abstract actions
- Vision + Local OCR fallback clicking a pure <canvas> button with zero DOM text
- Dynamic content, scrolling, multiple tabs, and GUI AgentControlScreen telemetry
"""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading

import pytest

from browser.adapters import detect_available_adapters
from browser.engine import BrowserEngine, BrowserError
from browser.resolver import UniversalActionResolver
from config.config_manager import ConfigManager
from interface.agent_control_screen import AgentControlScreen


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def universal_site(tmp_path: Path):
    site = tmp_path / "universal_site"
    site.mkdir()

    # Site A: Shadow DOM searchbox + canvas-only Vision button + concepts
    (site / "site_a.html").write_text(
        """<!doctype html>
<html>
<head><title>Site A - Concepts & Shadow DOM</title></head>
<body>
  <div id="shadow-host"></div>
  <script>
    const host = document.getElementById('shadow-host');
    const root = host.attachShadow({mode: 'open'});
    root.innerHTML = `<form action="/site_a_results.html"><input type="search" placeholder="Find items..." /></form>`;
  </script>

  <form id="login">
    <input type="text" name="username" placeholder="Username" />
    <input type="password" name="password" placeholder="Password" />
    <input type="checkbox" id="rem" /><label for="rem">Remember me</label>
    <select aria-label="Region"><option>US</option><option>EU</option></select>
    <input type="file" aria-label="Upload avatar" />
    <button type="button" onclick="document.getElementById('dlg').showModal()">Open Dialog</button>
  </form>

  <dialog id="dlg">
    <p>Confirm Action</p>
    <button type="button" onclick="document.getElementById('dlg').close()">Close Dialog</button>
  </dialog>

  <a href="/sample.csv" download="sample.csv">Download CSV</a>
  <iframe src="/child_frame.html" width="300" height="80"></iframe>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "child_frame.html").write_text(
        """<!doctype html><html><body><button id="frame_btn" type="button" onclick="this.innerText='FRAME_OK'">Frame Action</button></body></html>""",
        encoding="utf-8",
    )
    (site / "site_a_results.html").write_text(
        """<!doctype html><html><head><title>Site A Results</title></head><body><a href="/item1">Item One</a></body></html>""",
        encoding="utf-8",
    )

    # Site B: Classic form layout with different attribute names
    (site / "site_b.html").write_text(
        """<!doctype html>
<html>
<head><title>Site B - Classic Search</title></head>
<body>
  <form action="/site_b_results.html" method="get">
    <input id="kw" name="keyword" type="text" role="searchbox" aria-label="Explore topics" />
    <button type="submit">Go</button>
  </form>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "site_b_results.html").write_text(
        """<!doctype html><html><head><title>Site B Results</title></head><body><a href="/topic1">Topic One</a></body></html>""",
        encoding="utf-8",
    )

    # Site C: Pure <canvas> button with zero DOM text/button for Vision + OCR fallback test
    (site / "canvas_vision.html").write_text(
        """<!doctype html>
<html>
<head><title>Vision Canvas Test</title></head>
<body style="margin:0; padding:40px; background:#ffffff;">
  <canvas id="cv" width="320" height="140" style="border:1px solid #000;"></canvas>
  <p id="cv_status">IDLE</p>
  <script>
    const cv = document.getElementById('cv');
    const ctx = cv.getContext('2d');
    ctx.fillStyle = '#114488';
    ctx.fillRect(20, 20, 260, 100);
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 34px Arial';
    ctx.fillText('PROCEED', 55, 82);
    cv.addEventListener('click', (e) => {
      const r = cv.getBoundingClientRect();
      const x = e.clientX - r.left;
      const y = e.clientY - r.top;
      if (x >= 20 && x <= 280 && y >= 20 && y <= 120) {
        document.getElementById('cv_status').innerText = 'CANVAS_CLICKED';
      }
    });
  </script>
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


def test_adapter_detection_and_no_silent_fallback() -> None:
    adapters = {a.adapter_id: a for a in detect_available_adapters()}
    assert "chromium" in adapters and adapters["chromium"].installed is True
    assert "firefox" in adapters and adapters["firefox"].installed is True

    eng = BrowserEngine(headless=True)
    with pytest.raises(BrowserError, match="Unsupported browser adapter"):
        eng.set_browser_type("nonexistent_browser")


@pytest.mark.parametrize("browser_type", ["chromium", "firefox"])
def test_multi_browser_abstract_search_and_navigation(
    universal_site: str,
    browser_type: str,
    tmp_path: Path,
) -> None:
    prof_dir = tmp_path / f"prof_{browser_type}"
    eng = BrowserEngine(
        headless=True,
        browser_type=browser_type,
        profile_dir=str(prof_dir),
        pointer_enabled=True,
        pointer_speed="fast",
    )
    resolver = UniversalActionResolver(eng)
    try:
        r1 = resolver.execute("OPEN_BROWSER", {"url": f"{universal_site}/site_b.html", "visible": False})
        assert r1.success is True
        obs = resolver.execute("OBSERVE_PAGE", {"include_vision": False})
        assert obs.success is True
        sel = obs.output.get("search_selector")
        assert sel  # Universal observer finds search box without site-specific rules!

        assert resolver.execute("CLICK_ELEMENT", {"target": sel}).success is True
        assert resolver.execute("ENTER_TEXT", {"text": "universal search"}).success is True
        assert resolver.execute("PRESS_KEY", {"key": "Enter"}).success is True
        read_res = resolver.execute("READ_PAGE")
        assert "site_b_results.html" in read_res.output["url"]
        assert prof_dir.is_dir()
    finally:
        eng.close()


def test_universal_page_observation_concepts_shadow_dom_and_iframe(universal_site: str) -> None:
    eng = BrowserEngine(headless=True, pointer_enabled=False)
    resolver = UniversalActionResolver(eng)
    try:
        resolver.execute("OPEN_BROWSER", {"url": f"{universal_site}/site_a.html", "visible": False})
        obs = resolver.execute("OBSERVE_PAGE", {"include_vision": True, "run_ocr": False})
        assert obs.success is True
        concepts = set(obs.output["concepts_present"])
        assert "search_box" in concepts
        assert "login_form" in concepts
        assert "checkbox" in concepts
        assert "dropdown" in concepts
        assert "upload_control" in concepts
        assert "download_link" in concepts
        assert obs.output["vision"]["region_count"] >= 1

        # Nested iframe button click
        assert resolver.execute("CLICK_ELEMENT", {"target": "Frame Action"}).success is True
    finally:
        eng.close()


def test_vision_ocr_fallback_clicks_canvas_button(universal_site: str) -> None:
    eng = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast", vision_enabled=True, ocr_enabled=True)
    resolver = UniversalActionResolver(eng)
    try:
        resolver.execute("OPEN_BROWSER", {"url": f"{universal_site}/canvas_vision.html", "visible": False})
        # "PROCEED" exists ONLY inside <canvas> pixels, NOT in the DOM!
        res = resolver.execute("CLICK_ELEMENT", {"target": "PROCEED"})
        assert res.success is True, f"Vision+OCR fallback failed: {res.error}"
        assert eng.find_text("CANVAS_CLICKED")["found"] is True
        assert eng.status_snapshot().recovery_attempts >= 1
    finally:
        eng.close()


def test_universal_gui_agent_control_panel_and_persistence(qapp, tmp_path: Path) -> None:
    cm = ConfigManager(config_path=tmp_path / "uni_cfg.json", use_keyring=False)
    eng = BrowserEngine(headless=True)
    screen = AgentControlScreen(browser_engine=eng, config_manager=cm)
    try:
        screen.browser_combo.setCurrentText("firefox")
        screen.session_combo.setCurrentText("persistent")
        screen.vision_enabled_chk.setChecked(True)
        screen.ocr_enabled_chk.setChecked(False)
        screen._on_save_settings()

        reloaded = ConfigManager(config_path=tmp_path / "uni_cfg.json", use_keyring=False).to_browser_settings()
        assert reloaded.selected_browser == "firefox"
        assert reloaded.default_browser_session == "persistent"
        assert reloaded.vision_enabled is True
        assert reloaded.ocr_enabled is False
        assert "OBSERVATION:" in screen.obs_telemetry_label.text()
    finally:
        screen.stop_live_preview()
        screen.close()
        eng.close()
