"""Centralized Playwright browser tools registered in ZETRO's ToolRegistry.

All AI providers (Ollama, Gemini, Groq, OpenAI) share these exact 16 tools.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any

from browser.engine import (
    BrowserEngine,
    BrowserError,
    BrowserSecurityError,
    get_shared_browser_engine,
)
from browser.security import redact_browser_secrets, validate_browser_url
from security.permissions import FileOperation
from tools.registry import ToolParameter, ToolRegistry, ToolResult, ToolSpec


def _resolve_engine(browser_engine: BrowserEngine | None) -> BrowserEngine:
    return browser_engine if browser_engine is not None else get_shared_browser_engine()


def _sanitize_output(value: Any) -> Any:
    if isinstance(value, str):
        return redact_browser_secrets(value)
    if isinstance(value, dict):
        return {k: _sanitize_output(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_output(v) for v in value]
    return value


def _fail(exc: Exception) -> ToolResult:
    msg = redact_browser_secrets(str(exc)).strip()
    if not msg:
        msg = f"{type(exc).__name__}: browser operation failed."
    return ToolResult(success=False, error=msg)


def register_browser_tools(
    registry: ToolRegistry,
    browser_engine: BrowserEngine | None = None,
) -> None:
    """Register all validated browser automation tools in `registry`."""
    resolved_eng = _resolve_engine(browser_engine)
    setattr(registry, "_browser_engine", resolved_eng)

    def _engine() -> BrowserEngine:
        return resolved_eng

    def _tool_browser_open(
        url: str | None = "",
        headless: bool = False,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            raw_url = (url or "").strip()
            if raw_url.lower() == "about:blank":
                raw_url = ""
            clean_url = validate_browser_url(raw_url) if raw_url else ""
            data = _engine().open(headless=bool(headless), url=clean_url)
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_navigate(
        url: str,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            clean_url = validate_browser_url((url or "").strip())
            data = _engine().navigate(clean_url)
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_new_tab(
        url: str | None = "",
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            raw_url = (url or "").strip()
            if raw_url.lower() == "about:blank":
                raw_url = ""
            clean_url = validate_browser_url(raw_url) if raw_url else ""
            data = _engine().new_tab(url=clean_url)
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_close_tab(
        tab_id: str | None = "",
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            raw_tid = str(tab_id or "").strip()
            tid = int(raw_tid) if raw_tid.isdigit() else None
            data = _engine().close_tab(tab_id=tid)
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_list_tabs(permission_manager: Any = None) -> ToolResult:
        try:
            data = _engine().list_tabs()
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_click(
        target: str,
        role: str | None = "",
        exact: bool = False,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().click(
                selector_or_text=target or "",
                role=(role or "").strip(),
                exact=bool(exact),
            )
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_type(
        text: str,
        target: str | None = "",
        clear_first: bool = False,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().type_text(
                selector_or_label=(target or "").strip(),
                text=text,
                clear_first=bool(clear_first),
            )
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_fill(
        target: str,
        value: str,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().fill(selector_or_label=(target or "").strip(), value=value)
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_press_key(
        key: str,
        target: str | None = "",
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().press_key(
                key=key or "",
                selector_or_label=(target or "").strip(),
            )
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_scroll(
        direction: str = "down",
        amount: int = 600,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().scroll(direction=direction, amount=int(amount))
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_read_page(
        max_chars: int = 8000,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().read_page(max_chars=int(max_chars))
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_inspect(permission_manager: Any = None) -> ToolResult:
        try:
            data = _engine().inspect_page()
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_observe(
        include_vision: bool = False,
        run_ocr: bool = False,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().observe_page(
                include_vision=bool(include_vision),
                run_ocr=bool(run_ocr),
            )
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_play_media(
        timeout_ms: int = 4000,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().play_media(timeout_ms=int(timeout_ms))
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_hybrid_agent(
        objective: str,
        start_url: str | None = "",
        max_steps: int = 8,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            from browser.visual_reasoner import VisualReasoningEngine, run_visual_step_loop

            eng = _engine()
            raw_url = (start_url or "").strip()
            if raw_url:
                clean_url = validate_browser_url(raw_url)
                eng.open(headless=eng.headless, url=clean_url)
            elif not eng.status_snapshot().running:
                eng.open(headless=eng.headless, url="")

            router = getattr(registry, "_ai_router", None)
            if router is None:
                return ToolResult(success=False, error="No AI router attached for hybrid vision reasoning.")

            reasoner = VisualReasoningEngine(router, eng.screenshot_engine)
            res = run_visual_step_loop(
                eng,
                reasoner,
                task_objective=objective,
                max_iterations=max(1, min(int(max_steps), 12)),
            )
            if res.get("status") in {"FAILED", "TIMEOUT"}:
                return ToolResult(success=False, error=str(res.get("error") or res.get("status")))
            return ToolResult(success=True, output=_sanitize_output(res))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_action(
        action: str,
        target: str | None = "",
        text: str | None = "",
        url: str | None = "",
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            from browser.resolver import UniversalActionResolver

            resolver = UniversalActionResolver(_engine())
            res = resolver.execute(
                action,
                {
                    "target": target or "",
                    "text": text or "",
                    "value": text or "",
                    "url": url or "",
                },
            )
            if not res.success:
                return ToolResult(success=False, error=redact_browser_secrets(res.error or "Action failed"))
            return ToolResult(success=True, output=_sanitize_output(res.output))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_find_text(
        query: str,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().find_text(query=query)
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_extract_links(
        max_links: int = 30,
        filter_text: str = "",
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().extract_links(
                max_links=int(max_links),
                filter_text=filter_text.strip() or None,
            )
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_take_screenshot(
        output_path: str = "",
        full_page: bool = False,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            raw_path = str(output_path or "").strip()
            if raw_path:
                target_path = (
                    permission_manager.validate_path(raw_path)
                    if permission_manager is not None
                    else Path(raw_path).resolve()
                )
            else:
                shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
                shot_dir.mkdir(parents=True, exist_ok=True)
                target_path = shot_dir / f"zetro_browser_{int(time.time() * 1000)}.png"

            data = _engine().take_screenshot(
                output_path=str(target_path),
                full_page=bool(full_page),
            )
            saved = str(data.get("screenshot_path", target_path))
            return ToolResult(
                success=True,
                output=_sanitize_output(data),
                files_changed=[saved],
            )
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_go_back(permission_manager: Any = None) -> ToolResult:
        try:
            data = _engine().go_back()
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_go_forward(permission_manager: Any = None) -> ToolResult:
        try:
            data = _engine().go_forward()
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_refresh(permission_manager: Any = None) -> ToolResult:
        try:
            data = _engine().refresh()
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_switch_tab(
        tab_id: int,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().switch_tab(int(tab_id))
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_move_pointer(
        x: int,
        y: int,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().move_pointer(float(x), float(y))
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    def _tool_browser_click_at(
        x: int,
        y: int,
        permission_manager: Any = None,
    ) -> ToolResult:
        try:
            data = _engine().click_at(float(x), float(y))
            return ToolResult(success=True, output=_sanitize_output(data))
        except (BrowserError, BrowserSecurityError, Exception) as exc:
            return _fail(exc)

    specs = (
        ToolSpec(
            name="browser_open",
            description="Launch or reuse the Chromium browser session and optionally open a URL.",
            parameters=(
                ToolParameter("url", str, required=False, description="Optional initial URL to open", default=""),
                ToolParameter("headless", bool, required=False, description="Run headless (true) or visible window (false)", default=False),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_open,
        ),
        ToolSpec(
            name="browser_navigate",
            description="Navigate the active browser tab to a target URL.",
            parameters=(
                ToolParameter("url", str, required=True, description="Target http://, https://, or approved local file URL"),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_navigate,
        ),
        ToolSpec(
            name="browser_new_tab",
            description="Open a new browser tab, optionally navigating to a URL.",
            parameters=(
                ToolParameter("url", str, required=False, description="Optional URL for the new tab", default=""),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_new_tab,
        ),
        ToolSpec(
            name="browser_close_tab",
            description="Close a browser tab by tab_id (defaults to the active tab).",
            parameters=(
                ToolParameter("tab_id", str, required=False, description="Optional tab_id to close", default=""),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_close_tab,
        ),
        ToolSpec(
            name="browser_list_tabs",
            description="List all open browser tabs with tab_id, title, URL, and active flag.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_list_tabs,
        ),
        ToolSpec(
            name="browser_click",
            description="Click a page element using accessible role/text/label or a CSS selector.",
            parameters=(
                ToolParameter("target", str, required=True, description="Visible text, accessible label, or CSS selector"),
                ToolParameter("role", str, required=False, description="Optional ARIA role (e.g. button, link)", default=""),
                ToolParameter("exact", bool, required=False, description="Whether text match should be exact", default=False),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_click,
        ),
        ToolSpec(
            name="browser_type",
            description="Type text into the currently focused input (after browser_click) or an optional target field.",
            parameters=(
                ToolParameter("text", str, required=True, description="Text to type"),
                ToolParameter("target", str, required=False, description="Optional field label, placeholder, or CSS selector", default=""),
                ToolParameter("clear_first", bool, required=False, description="Clear existing field text first", default=False),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_type,
        ),
        ToolSpec(
            name="browser_fill",
            description="Fill an input or textarea field with a value by label, placeholder, or CSS selector.",
            parameters=(
                ToolParameter("target", str, required=True, description="Field label, placeholder, or CSS selector"),
                ToolParameter("value", str, required=True, description="Value to fill"),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_fill,
        ),
        ToolSpec(
            name="browser_press_key",
            description="Press a keyboard key (e.g. Enter, Tab, Escape) optionally targeting a field.",
            parameters=(
                ToolParameter("key", str, required=True, description="Key name such as Enter, Tab, ArrowDown"),
                ToolParameter("target", str, required=False, description="Optional target element selector/label", default=""),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_press_key,
        ),
        ToolSpec(
            name="browser_scroll",
            description="Scroll the active page up, down, top, or bottom.",
            parameters=(
                ToolParameter("direction", str, required=False, description="Scroll direction: down, up, top, bottom", default="down"),
                ToolParameter("amount", int, required=False, description="Scroll pixel amount for up/down", default=600),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_scroll,
        ),
        ToolSpec(
            name="browser_read_page",
            description="Read the visible text, title, and URL of the active browser page.",
            parameters=(
                ToolParameter("max_chars", int, required=False, description="Maximum characters to return", default=8000),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_read_page,
        ),
        ToolSpec(
            name="browser_inspect",
            description="Inspect visible interactive elements (roles, labels, placeholders, selectors) and identify search inputs.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_inspect,
        ),
        ToolSpec(
            name="browser_observe",
            description="Observe normalized page structure (DOM, Shadow DOM, accessibility, concepts) with optional Vision+OCR.",
            parameters=(
                ToolParameter("include_vision", bool, required=False, description="Capture screenshot and detect visual UI regions", default=False),
                ToolParameter("run_ocr", bool, required=False, description="Run local OCR on captured screenshot", default=False),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_observe,
        ),
        ToolSpec(
            name="browser_play_media",
            description="Inspect, play, and verify playback of a visible HTML5 video/audio player on the active page.",
            parameters=(
                ToolParameter("timeout_ms", int, required=False, description="Bounded verification timeout in ms", default=4000),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_play_media,
        ),
        ToolSpec(
            name="browser_hybrid_agent",
            description="Run a closed-loop Hybrid Vision + DOM browser agent (screenshot + DOM -> AI decision -> visible pointer -> verify) for multi-step web tasks.",
            parameters=(
                ToolParameter("objective", str, required=True, description="User task objective to accomplish in the browser"),
                ToolParameter("start_url", str, required=False, description="Optional initial URL to open", default=""),
                ToolParameter("max_steps", int, required=False, description="Maximum hybrid observe-act-verify cycles", default=8),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_hybrid_agent,
        ),
        ToolSpec(
            name="browser_action",
            description="Execute an abstract browser action (CLICK_ELEMENT, ENTER_TEXT, REPLACE_TEXT, OBSERVE_PAGE, etc.) via UniversalActionResolver.",
            parameters=(
                ToolParameter("action", str, required=True, description="Abstract action name"),
                ToolParameter("target", str, required=False, description="Optional target element/label/selector", default=""),
                ToolParameter("text", str, required=False, description="Optional text or value", default=""),
                ToolParameter("url", str, required=False, description="Optional URL", default=""),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_action,
        ),
        ToolSpec(
            name="browser_find_text",
            description="Find matching text occurrences and snippets on the active browser page.",
            parameters=(
                ToolParameter("query", str, required=True, description="Text substring to search for on the page"),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_find_text,
        ),
        ToolSpec(
            name="browser_extract_links",
            description="Extract clickable hyperlinks (text and URL) from the active browser page.",
            parameters=(
                ToolParameter("max_links", int, required=False, description="Maximum number of links to return", default=30),
                ToolParameter("filter_text", str, required=False, description="Optional filter matched against link text or URL", default=""),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_extract_links,
        ),
        ToolSpec(
            name="browser_take_screenshot",
            description="Capture a PNG screenshot of the active browser page.",
            parameters=(
                ToolParameter("output_path", str, required=False, description="Optional output PNG file path", default=""),
                ToolParameter("full_page", bool, required=False, description="Capture full scrollable page", default=False),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_take_screenshot,
        ),
        ToolSpec(
            name="browser_go_back",
            description="Navigate backward in the active tab's history.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_go_back,
        ),
        ToolSpec(
            name="browser_go_forward",
            description="Navigate forward in the active tab's history.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_go_forward,
        ),
        ToolSpec(
            name="browser_refresh",
            description="Reload/refresh the active browser page.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_refresh,
        ),
        ToolSpec(
            name="browser_switch_tab",
            description="Switch focus to an open browser tab by numeric tab_id.",
            parameters=(
                ToolParameter("tab_id", int, required=True, description="Numeric tab_id to activate"),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_switch_tab,
        ),
        ToolSpec(
            name="browser_move_pointer",
            description="Move the visible ZETRO browser pointer within the viewport (x, y).",
            parameters=(
                ToolParameter("x", int, required=True, description="Viewport X coordinate"),
                ToolParameter("y", int, required=True, description="Viewport Y coordinate"),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_move_pointer,
        ),
        ToolSpec(
            name="browser_click_at",
            description="Click at viewport coordinates (x, y) inside the dedicated browser.",
            parameters=(
                ToolParameter("x", int, required=True, description="Viewport X coordinate"),
                ToolParameter("y", int, required=True, description="Viewport Y coordinate"),
            ),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_browser_click_at,
        ),
    )

    for spec in specs:
        registry.register(spec)
