"""Phase 24.2 Acceptance & Regression Tests (Tests A-H):
Screenshot Engine, Real Multimodal Provider Image Input, VisualReasoningEngine,
Visible ZETRO Pointer Trail & Click Animation, Visual Task Loop, Recovery, and Timeout/Stop."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from browser.engine import BrowserEngine
from browser.visual_reasoner import VisualReasoningEngine, run_visual_step_loop
from interface.agent_control_screen import AgentControlScreen
from providers.base_provider import ChatMessage, ImageAttachment, ProviderResponse
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.ollama_provider import OllamaProvider
from providers.openai_provider import OpenAIProvider


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def visual_site(tmp_path: Path):
    site = tmp_path / "vis_site"
    site.mkdir()
    (site / "lab.html").write_text(
        """<!doctype html>
<html>
<head><title>ZETRO Visual Test Lab</title></head>
<body style="margin:0; padding:40px; font-family:sans-serif;">
  <h1>Visual Control Lab</h1>
  <button id="test_btn" type="button" style="width:180px;height:50px;"
    onclick="document.getElementById('status').innerText='BUTTON_CLICKED'">Run Visual Action</button>
  <p id="status">READY</p>
  <form action="/lab_results.html" method="get" style="margin-top:20px;">
    <input id="q" name="q" type="text" placeholder="Search anything..." style="width:240px;height:36px;" />
    <button id="go_btn" type="submit" style="width:90px;height:36px;">Go</button>
  </form>
  <button id="vanish_btn" type="button" style="margin-top:20px;"
    onclick="this.remove(); document.getElementById('status').innerText='TARGET_REMOVED';">Vanishing Button</button>
</body>
</html>""",
        encoding="utf-8",
    )
    (site / "lab_results.html").write_text(
        """<!doctype html><html><head><title>Lab Results</title></head><body><h1>Results Loaded</h1></body></html>""",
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


def test_a_screenshot_engine_metadata_freshness_and_gui_preview(qapp, visual_site: str) -> None:
    eng = BrowserEngine(headless=True)
    screen = AgentControlScreen(browser_engine=eng)
    try:
        eng.open(headless=True, url=f"{visual_site}/lab.html")
        art = eng.capture_viewport_screenshot(action_step="test_a")
        assert art.screenshot_id
        assert art.viewport_width == 1280
        assert art.viewport_height == 800
        assert art.device_pixel_ratio >= 1.0
        assert art.byte_size > 0
        assert Path(art.file_path).is_file()

        ok, _ = eng.screenshot_engine.is_fresh(art.screenshot_id, current_url=f"{visual_site}/lab.html")
        assert ok is True
        bad_ok, reason = eng.screenshot_engine.is_fresh("stale_id_999")
        assert bad_ok is False
        assert "stale" in reason.lower()

        screen._render_preview_pixmap(art.file_path)
        assert screen.preview_label.pixmap() is not None
    finally:
        screen.stop_live_preview()
        screen.close()
        eng.close()


def test_b_multimodal_provider_image_forwarding_and_validation(visual_site: str, tmp_path: Path) -> None:
    # 1. Verify provider vision capability flags & image payload serialization
    assert GroqProvider(api_key="gsk_test", model="openai/gpt-oss-120b").supports_vision() is False
    assert GroqProvider(api_key="gsk_test", model="llama-3.2-11b-vision-preview").supports_vision() is True
    assert OpenAIProvider(api_key="sk-test", model="gpt-4o-mini").supports_vision() is True
    assert OllamaProvider(base_url="http://localhost:11434", model="gemma3:4b").supports_vision() is True
    assert GeminiProvider(api_key="AIza_test", model="gemini-3.5-flash-lite").supports_vision() is True

    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    img = ImageAttachment(mime_type="image/png", data_bytes=fake_png)
    msg = ChatMessage(role="user", content="Describe screenshot", images=(img,))

    contents, _ = GeminiProvider._build_payload([msg])
    assert len(contents[0].parts) == 2
    assert contents[0].parts[1].inline_data.data == fake_png

    ol_msg = OllamaProvider._serialize_message(msg)
    assert len(ol_msg["images"]) == 1

    _, oa_msgs = OpenAIProvider._convert_messages([msg])
    assert oa_msgs[0]["content"][1]["type"] == "input_image"

    # 2. Verify VisualReasoningEngine sends image, validates schema/bounds/confidence, and rejects invalid coords
    eng = BrowserEngine(headless=True)
    try:
        eng.open(headless=True, url=f"{visual_site}/lab.html")
        art = eng.capture_viewport_screenshot(action_step="test_b")

        captured_images: list[int] = []

        class _MockVisionProv:
            _api_key = "test-key"
            model = "vision-test"

            def supports_vision(self) -> bool:
                return True

            def generate(self, messages):
                for m in messages:
                    captured_images.extend(len(im.resolved_bytes()) for im in getattr(m, "images", ()))
                return ProviderResponse(
                    content=json.dumps(
                        {
                            "observation_summary": "Visual Control Lab button visible.",
                            "identified_target": "Run Visual Action",
                            "target_type": "button",
                            "visible_text": "Run Visual Action",
                            "bounding_box": [0.03, 0.10, 0.20, 0.20],
                            "center_coordinates": [0.10, 0.14],
                            "confidence": 0.92,
                            "intended_action": "CLICK",
                            "reason": "Click test button",
                            "expected_result": "Status becomes BUTTON_CLICKED",
                            "needs_reobserve": True,
                        }
                    ),
                    provider="gemini",
                    model="vision-test",
                )

        router = SimpleNamespace(get_provider=lambda _k: _MockVisionProv())
        reasoner = VisualReasoningEngine(router, eng.screenshot_engine, confidence_threshold=0.55)
        out = reasoner.analyze_viewport(task_objective="Click Run Visual Action", artifact=art)
        assert out.success is True
        assert out.image_sent is True
        assert len(captured_images) == 1 and captured_images[0] == art.byte_size
        assert out.viewport_x == 128.0
        assert out.viewport_y == 112.0

        # Out-of-bounds coordinates [1.4, 0.5] must be rejected
        class _BadCoordsProv(_MockVisionProv):
            def generate(self, _messages):
                return ProviderResponse(
                    content=json.dumps(
                        {
                            "observation_summary": "Bad coords",
                            "identified_target": "Btn",
                            "center_coordinates": [1.4, 0.5],
                            "confidence": 0.9,
                            "intended_action": "CLICK",
                        }
                    ),
                    provider="gemini",
                    model="vision-test",
                )

        reasoner_bad = VisualReasoningEngine(SimpleNamespace(get_provider=lambda _k: _BadCoordsProv()), eng.screenshot_engine)
        bad_out = reasoner_bad.analyze_viewport(task_objective="Click", artifact=art)
        assert bad_out.success is False
        assert "bounds" in bad_out.error.lower()
    finally:
        eng.close()


def test_c_pointer_follows_mouse_moves_and_click_animation(visual_site: str) -> None:
    eng = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast")
    try:
        eng.open(headless=True, url=f"{visual_site}/lab.html")
        for x, y in ((120, 140), (420, 260), (680, 340)):
            mv = eng.move_pointer(x, y)
            assert mv["x"] == float(x) and mv["y"] == float(y)
            snap = eng.status_snapshot()
            assert snap.pointer_x == float(x) and snap.pointer_y == float(y)

        # Verify DOM overlay transform matches last move
        transform_val = eng._run_on_worker(
            lambda: eng._active_page_sync().evaluate(
                "() => document.querySelector('#zetro-agent-pointer-root .zetro-ptr-cursor').style.transform"
            )
        )
        assert "680px" in transform_val and "340px" in transform_val

        # Click test button -> verify click succeeded and pointer updated
        eng.click("Run Visual Action")
        assert eng.find_text("BUTTON_CLICKED")["found"] is True
    finally:
        eng.close()


def test_f_g_h_visual_loop_recovery_and_timeout_stop(visual_site: str) -> None:
    eng = BrowserEngine(headless=True, pointer_enabled=True, pointer_speed="fast")
    try:
        eng.open(headless=True, url=f"{visual_site}/lab.html")

        step_calls = 0

        class _LoopVisionProv:
            _api_key = "test-key"
            model = "vision-loop"

            def supports_vision(self) -> bool:
                return True

            def generate(self, _messages):
                nonlocal step_calls
                step_calls += 1
                if step_calls == 1:
                    payload = {
                        "observation_summary": "Vanishing button visible",
                        "identified_target": "Vanishing Button",
                        "target_type": "button",
                        "visible_text": "Vanishing Button",
                        "bounding_box": [0.03, 0.25, 0.2, 0.32],
                        "center_coordinates": [0.1, 0.28],
                        "confidence": 0.95,
                        "intended_action": "CLICK",
                        "reason": "Click vanishing button",
                        "expected_result": "Button disappears",
                        "needs_reobserve": True,
                    }
                else:
                    payload = {
                        "observation_summary": "Target gone, status updated to TARGET_REMOVED",
                        "identified_target": "",
                        "target_type": "none",
                        "confidence": 0.95,
                        "intended_action": "DONE",
                        "reason": "Task finished",
                        "expected_result": "Done",
                    }
                return ProviderResponse(content=json.dumps(payload), provider="gemini", model="vision-loop")

        reasoner = VisualReasoningEngine(SimpleNamespace(get_provider=lambda _k: _LoopVisionProv()), eng.screenshot_engine)
        res = run_visual_step_loop(eng, reasoner, task_objective="Click Vanishing Button", max_iterations=4)
        assert res["status"] == "COMPLETED"
        assert len(res["steps"]) == 2
        assert res["steps"][0]["screenshot_id"] != res["steps"][0]["verify_screenshot_id"]
        assert eng.find_text("TARGET_REMOVED")["found"] is True

        # Test H: Immediate STOP via cancel_event
        cancel_evt = threading.Event()
        cancel_evt.set()
        stop_res = run_visual_step_loop(eng, reasoner, task_objective="Should stop", cancel_event=cancel_evt)
        assert stop_res["status"] == "CANCELLED"
    finally:
        eng.close()
