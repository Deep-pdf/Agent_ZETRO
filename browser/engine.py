"""Thread-safe Playwright Chromium automation engine for ZETRO."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import logging
from pathlib import Path
import queue
import threading
from typing import Any, Callable

from browser.pointer import (
    SPEED_DURATION_MS,
    get_pointer_init_script,
    remove_pointer_overlay,
    update_pointer_overlay,
)
from browser.security import (
    BrowserSecurityError,
    is_destructive_guess_target,
    redact_browser_secrets,
    validate_browser_url,
)


class BrowserError(RuntimeError):
    """Raised when a browser operation fails or cannot locate a target element."""


@dataclass(frozen=True)
class BrowserTabInfo:
    """Metadata for a single open browser tab."""

    tab_id: int
    title: str
    url: str
    active: bool


@dataclass(frozen=True)
class BrowserStatusSnapshot:
    """Live snapshot of the browser engine state for the GUI."""

    running: bool
    headless: bool
    active_tab_id: int | None
    url: str
    title: str
    tabs: tuple[BrowserTabInfo, ...] = ()
    last_screenshot_path: str = ""
    last_error: str = ""
    pointer_enabled: bool = True
    pointer_speed: str = "normal"
    pointer_x: float = 0.0
    pointer_y: float = 0.0
    pointer_state: str = "idle"
    current_action: str = ""
    last_action: str = ""
    csp_fallback: bool = False


class BrowserEngine:
    """Manages a dedicated visible Playwright Chromium session on a thread-safe worker."""

    VIEWPORT_WIDTH: int = 1280
    VIEWPORT_HEIGHT: int = 800

    def __init__(
        self,
        *,
        headless: bool = False,
        default_timeout_ms: int = 12000,
        executable_path: str = "",
        pointer_enabled: bool = True,
        pointer_speed: str = "normal",
    ) -> None:
        self._headless = bool(headless)
        self._default_timeout_ms = max(2000, int(default_timeout_ms))
        self._executable_path = (executable_path or "").strip()
        self._pointer_enabled = bool(pointer_enabled)
        self._pointer_speed = (pointer_speed or "normal").lower()
        if self._pointer_speed not in SPEED_DURATION_MS:
            self._pointer_speed = "normal"
        self._logger = logging.getLogger("zetro.browser.engine")

        self._lock = threading.RLock()
        self._cmd_queue: queue.Queue[tuple[Callable[[], Any], Future[Any]] | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None

        # Playwright objects (accessed strictly inside _worker_thread)
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._pages: list[Any] = []
        self._active_idx: int = -1
        self._last_screenshot_path: str = ""
        self._last_error: str = ""
        self._pointer_x: float = 640.0
        self._pointer_y: float = 400.0
        self._pointer_state: str = "idle"
        self._current_action: str = ""
        self._last_action: str = ""
        self._csp_fallback: bool = False

    @property
    def headless(self) -> bool:
        return self._headless

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._cmd_queue = queue.Queue()
            t = threading.Thread(target=self._worker_loop, name="zetro-playwright", daemon=True)
            self._worker_thread = t
            t.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._cmd_queue.get()
            if item is None:
                self._shutdown_playwright_sync()
                break
            fn, fut = item
            try:
                res = fn()
                fut.set_result(res)
            except Exception as exc:
                fut.set_exception(exc)

    def _run_on_worker(self, fn: Callable[[], Any], timeout_s: float = 45.0) -> Any:
        self._ensure_worker()
        fut: Future[Any] = Future()
        self._cmd_queue.put((fn, fut))
        return fut.result(timeout=timeout_s)

    def _shutdown_playwright_sync(self) -> None:
        for page in list(self._pages):
            try:
                if not page.is_closed():
                    page.close()
            except Exception:
                pass
        self._pages.clear()
        self._active_idx = -1
        for obj in (self._context, self._browser, self._pw):
            if obj is not None:
                try:
                    if hasattr(obj, "close"):
                        obj.close()
                    elif hasattr(obj, "stop"):
                        obj.stop()
                except Exception:
                    pass
        self._context = None
        self._browser = None
        self._pw = None

    def _ensure_session_sync(self, headless: bool | None = None) -> Any:
        if headless is not None and self._browser is not None and headless != self._headless:
            # Mode changed -> restart cleanly
            self._shutdown_playwright_sync()
            self._headless = bool(headless)
        elif headless is not None:
            self._headless = bool(headless)

        if self._browser is None or not self._browser.is_connected():
            self._shutdown_playwright_sync()
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise BrowserError(
                    "Playwright is not installed. Run: pip install playwright && playwright install chromium"
                ) from exc

            try:
                self._pw = sync_playwright().start()
                launch_kwargs: dict[str, Any] = {"headless": self._headless}
                if self._executable_path:
                    launch_kwargs["executable_path"] = self._executable_path
                self._browser = self._pw.chromium.launch(**launch_kwargs)
                self._context = self._browser.new_context(
                    accept_downloads=False,
                    viewport={"width": self.VIEWPORT_WIDTH, "height": self.VIEWPORT_HEIGHT},
                )
                self._context.add_init_script(get_pointer_init_script())
                self._context.set_default_timeout(self._default_timeout_ms)
                self._pages = []
                self._active_idx = -1
            except Exception as exc:
                self._shutdown_playwright_sync()
                msg = str(exc)
                if "Executable doesn't exist" in msg or "playwright install" in msg.lower():
                    raise BrowserError(
                        "Chromium browser binary is not installed. Run: playwright install chromium"
                    ) from exc
                raise BrowserError(f"Failed to launch Chromium ({type(exc).__name__}): {msg}") from exc

        # Prune closed tabs
        self._pages = [p for p in self._pages if not p.is_closed()]
        if not self._pages:
            page = self._context.new_page()
            page.set_default_timeout(self._default_timeout_ms)
            self._pages.append(page)
            self._active_idx = 0
        elif self._active_idx < 0 or self._active_idx >= len(self._pages):
            self._active_idx = len(self._pages) - 1
        return self._pages[self._active_idx]

    def _active_page_sync(self) -> Any:
        if self._browser is None or not self._browser.is_connected():
            raise BrowserError("Browser session is not running. Call browser_open first.")
        self._pages = [p for p in self._pages if not p.is_closed()]
        if not self._pages:
            raise BrowserError("No open browser tabs. Call browser_new_tab or browser_open.")
        if self._active_idx < 0 or self._active_idx >= len(self._pages):
            self._active_idx = len(self._pages) - 1
        return self._pages[self._active_idx]

    def _tab_snapshot_sync(self) -> BrowserStatusSnapshot:
        running = self._browser is not None and self._browser.is_connected()
        if not running:
            return BrowserStatusSnapshot(
                running=False,
                headless=self._headless,
                active_tab_id=None,
                url="",
                title="",
                tabs=(),
                last_screenshot_path=self._last_screenshot_path,
                last_error=self._last_error,
                pointer_enabled=self._pointer_enabled,
                pointer_speed=self._pointer_speed,
                pointer_x=self._pointer_x,
                pointer_y=self._pointer_y,
                pointer_state=self._pointer_state,
                current_action=self._current_action,
                last_action=self._last_action,
                csp_fallback=self._csp_fallback,
            )
        self._pages = [p for p in self._pages if not p.is_closed()]
        tabs: list[BrowserTabInfo] = []
        active_url = ""
        active_title = ""
        active_id: int | None = None
        for idx, p in enumerate(self._pages):
            is_act = idx == self._active_idx
            try:
                t = p.title() or "(untitled)"
            except Exception:
                t = "(loading)"
            try:
                u = redact_browser_secrets(p.url or "")
            except Exception:
                u = ""
            tabs.append(BrowserTabInfo(tab_id=idx, title=t, url=u, active=is_act))
            if is_act:
                active_id = idx
                active_url = u
                active_title = t
        return BrowserStatusSnapshot(
            running=True,
            headless=self._headless,
            active_tab_id=active_id,
            url=active_url,
            title=active_title,
            tabs=tuple(tabs),
            last_screenshot_path=self._last_screenshot_path,
            last_error=self._last_error,
            pointer_enabled=self._pointer_enabled,
            pointer_speed=self._pointer_speed,
            pointer_x=self._pointer_x,
            pointer_y=self._pointer_y,
            pointer_state=self._pointer_state,
            current_action=self._current_action,
            last_action=self._last_action,
            csp_fallback=self._csp_fallback,
        )

    def _clamp_viewport(self, x: float, y: float) -> tuple[float, float]:
        cx = max(0.0, min(float(x), float(self.VIEWPORT_WIDTH - 1)))
        cy = max(0.0, min(float(y), float(self.VIEWPORT_HEIGHT - 1)))
        return cx, cy

    def _animate_pointer_sync(
        self,
        page: Any,
        x: float,
        y: float,
        state: str,
        label: str,
        box: dict[str, float] | None = None,
    ) -> None:
        cx, cy = self._clamp_viewport(x, y)
        self._pointer_x = cx
        self._pointer_y = cy
        self._pointer_state = state
        self._current_action = label
        if not self._pointer_enabled:
            self._csp_fallback = False
            return
        ok = update_pointer_overlay(
            page,
            x=cx,
            y=cy,
            state=state,
            label=label,
            speed=self._pointer_speed,
            box=box,
        )
        self._csp_fallback = not ok

    def _animate_locator_sync(self, page: Any, loc: Any, state: str, label: str) -> None:
        try:
            box = loc.bounding_box()
        except Exception:
            box = None
        if box and box.get("width", 0) > 0 and box.get("height", 0) > 0:
            tx = float(box["x"]) + float(box["width"]) / 2.0
            ty = float(box["y"]) + float(box["height"]) / 2.0
            self._animate_pointer_sync(page, tx, ty, state, label, box=box)
        else:
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, state, label)

    def _locate_element_sync(
        self,
        page: Any,
        query: str,
        *,
        kind: str = "click",
        role: str = "",
        exact: bool = False,
    ) -> Any:
        """Intelligent element resolution: role -> label -> placeholder -> text -> CSS."""
        target = (query or "").strip()
        if not target:
            raise BrowserError("Element selector or text cannot be empty.")

        candidates: list[tuple[str, Any]] = []

        if role and role.strip():
            candidates.append((f"role={role}", page.get_by_role(role.strip(), name=target, exact=exact)))

        if kind in {"input", "type", "fill"}:
            candidates.append(("label", page.get_by_label(target, exact=exact)))
            candidates.append(("placeholder", page.get_by_placeholder(target, exact=exact)))
            candidates.append(("role=textbox", page.get_by_role("textbox", name=target, exact=exact)))
        else:
            candidates.append(("role=button", page.get_by_role("button", name=target, exact=exact)))
            candidates.append(("role=link", page.get_by_role("link", name=target, exact=exact)))
            candidates.append(("text", page.get_by_text(target, exact=exact)))

        # CSS / attribute selector fallback
        looks_css = any(ch in target for ch in ("#", ".", "[", "=", ">", ":")) or target in {"input", "textarea", "button", "a", "select"}
        if looks_css:
            candidates.insert(0, ("css", page.locator(target)))
        else:
            candidates.append(("css", page.locator(target)))

        for strategy, loc in candidates:
            try:
                cnt = loc.count()
            except Exception:
                continue
            if cnt == 1:
                return loc.first
            if cnt > 1:
                if exact or strategy == "css":
                    # If CSS matched multiple, pick first visible if unambiguous or report ambiguity
                    visible_indices = []
                    for i in range(min(cnt, 5)):
                        try:
                            if loc.nth(i).is_visible():
                                visible_indices.append(i)
                        except Exception:
                            pass
                    if len(visible_indices) == 1:
                        return loc.nth(visible_indices[0])
                raise BrowserError(
                    f"Ambiguous element '{target}' ({cnt} matches via {strategy}). Provide a more specific label, role, or selector."
                )

        raise BrowserError(f"Element not found: '{target}'.")

    def status_snapshot(self) -> BrowserStatusSnapshot:
        if self._worker_thread is None or not self._worker_thread.is_alive():
            return BrowserStatusSnapshot(
                running=False,
                headless=self._headless,
                active_tab_id=None,
                url="",
                title="",
                tabs=(),
                last_screenshot_path=self._last_screenshot_path,
                last_error=self._last_error,
                pointer_enabled=self._pointer_enabled,
                pointer_speed=self._pointer_speed,
                pointer_x=self._pointer_x,
                pointer_y=self._pointer_y,
                pointer_state=self._pointer_state,
                current_action=self._current_action,
                last_action=self._last_action,
                csp_fallback=self._csp_fallback,
            )
        return self._run_on_worker(self._tab_snapshot_sync)

    def set_pointer_enabled(self, enabled: bool) -> BrowserStatusSnapshot:
        def _op() -> BrowserStatusSnapshot:
            self._pointer_enabled = bool(enabled)
            if self._browser is not None and self._browser.is_connected():
                for page in list(self._pages):
                    if not page.is_closed():
                        if self._pointer_enabled:
                            update_pointer_overlay(
                                page,
                                x=self._pointer_x,
                                y=self._pointer_y,
                                state="idle",
                                label="ZETRO",
                                speed=self._pointer_speed,
                            )
                        else:
                            remove_pointer_overlay(page)
            return self._tab_snapshot_sync()

        return self._run_on_worker(_op)

    def set_pointer_speed(self, speed: str) -> None:
        cleaned = (speed or "normal").strip().lower()
        if cleaned in SPEED_DURATION_MS:
            self._pointer_speed = cleaned

    def set_timeout_ms(self, timeout_ms: int) -> None:
        val = max(2000, int(timeout_ms))
        self._default_timeout_ms = val
        if self._worker_thread is not None and self._worker_thread.is_alive():
            def _op() -> None:
                if self._context is not None:
                    self._context.set_default_timeout(val)
                for p in self._pages:
                    if not p.is_closed():
                        p.set_default_timeout(val)
            try:
                self._run_on_worker(_op)
            except Exception:
                pass

    def set_headless(self, headless: bool) -> BrowserStatusSnapshot:
        def _op() -> BrowserStatusSnapshot:
            if self._browser is not None and self._browser.is_connected():
                self._ensure_session_sync(headless=headless)
            else:
                self._headless = bool(headless)
            return self._tab_snapshot_sync()

        return self._run_on_worker(_op)

    def open(self, *, headless: bool | None = None, url: str = "") -> dict[str, Any]:
        clean_url = validate_browser_url(url) if url.strip() else ""

        def _op() -> dict[str, Any]:
            page = self._ensure_session_sync(headless=headless)
            if clean_url:
                try:
                    page.goto(clean_url, wait_until="domcontentloaded")
                except Exception as exc:
                    self._last_error = str(exc)
                    raise BrowserError(f"Navigation to '{clean_url}' failed: {exc}") from exc
            self._last_error = ""
            snap = self._tab_snapshot_sync()
            return {
                "running": snap.running,
                "headless": snap.headless,
                "active_tab_id": snap.active_tab_id,
                "url": snap.url,
                "title": snap.title,
                "tabs": [t.__dict__ for t in snap.tabs],
            }

        return self._run_on_worker(_op)

    def close(self) -> dict[str, Any]:
        with self._lock:
            t = self._worker_thread
            if t is None or not t.is_alive():
                return {"closed": True}
            self._cmd_queue.put(None)
            t.join(timeout=10.0)
            self._worker_thread = None
            return {"closed": True}

    def navigate(self, url: str) -> dict[str, Any]:
        clean_url = validate_browser_url(url)

        def _op() -> dict[str, Any]:
            page = self._ensure_session_sync()
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "waiting", "NAVIGATING")
            try:
                page.goto(clean_url, wait_until="domcontentloaded")
            except Exception as exc:
                self._last_error = str(exc)
                self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "error", "NAV ERROR")
                raise BrowserError(f"Navigation failed for '{clean_url}': {exc}") from exc
            self._last_error = ""
            self._last_action = f"Navigated to {clean_url}"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
                "active_tab_id": self._active_idx,
            }

        return self._run_on_worker(_op)

    def new_tab(self, url: str = "") -> dict[str, Any]:
        clean_url = validate_browser_url(url) if url.strip() else ""

        def _op() -> dict[str, Any]:
            self._ensure_session_sync()
            page = self._context.new_page()
            page.set_default_timeout(self._default_timeout_ms)
            self._pages.append(page)
            self._active_idx = len(self._pages) - 1
            if clean_url:
                try:
                    page.goto(clean_url, wait_until="domcontentloaded")
                except Exception as exc:
                    self._last_error = str(exc)
                    raise BrowserError(f"Navigation failed in new tab for '{clean_url}': {exc}") from exc
            return {
                "tab_id": self._active_idx,
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
                "tab_count": len(self._pages),
            }

        return self._run_on_worker(_op)

    def close_tab(self, tab_id: int | None = -1) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            self._active_page_sync()
            idx = self._active_idx if (tab_id is None or tab_id < 0) else tab_id
            if idx < 0 or idx >= len(self._pages):
                raise BrowserError(f"Invalid tab_id {tab_id}.")
            target = self._pages.pop(idx)
            if not target.is_closed():
                target.close()
            if not self._pages:
                self._active_idx = -1
            else:
                self._active_idx = min(idx, len(self._pages) - 1)
            return {"closed_tab_id": idx, "remaining_tabs": len(self._pages)}

        return self._run_on_worker(_op)

    def switch_tab(self, tab_id: int) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            self._active_page_sync()
            if tab_id < 0 or tab_id >= len(self._pages):
                raise BrowserError(f"Invalid tab_id {tab_id}.")
            self._active_idx = tab_id
            page = self._pages[tab_id]
            page.bring_to_front()
            return {"active_tab_id": tab_id, "url": redact_browser_secrets(page.url), "title": page.title() or ""}

        return self._run_on_worker(_op)

    def list_tabs(self) -> dict[str, Any]:
        snap = self.status_snapshot()
        return {
            "running": snap.running,
            "active_tab_id": snap.active_tab_id,
            "tabs": [t.__dict__ for t in snap.tabs],
        }

    def click(self, selector_or_text: str, role: str = "", exact: bool = False) -> dict[str, Any]:
        if is_destructive_guess_target(selector_or_text):
            raise BrowserSecurityError(
                f"Refused potential destructive/financial click target '{selector_or_text}' without explicit confirmation."
            )

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            loc = self._locate_element_sync(page, selector_or_text, kind="click", role=role, exact=exact)
            self._animate_locator_sync(page, loc, "clicking", f"CLICK: {selector_or_text[:18]}")
            loc.click()
            try:
                page.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass
            self._last_action = f"Clicked '{selector_or_text}'"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {
                "clicked": selector_or_text,
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
            }

        return self._run_on_worker(_op)

    def type_text(self, selector_or_label: str, text: str, clear_first: bool = True) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            loc = self._locate_element_sync(page, selector_or_label, kind="type")
            self._animate_locator_sync(page, loc, "typing", f"TYPE: {selector_or_label[:18]}")
            if clear_first:
                loc.fill("")
            loc.type(text)
            self._last_action = f"Typed into '{selector_or_label}'"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {"typed_into": selector_or_label, "length": len(text)}

        return self._run_on_worker(_op)

    def fill(self, selector_or_label: str, value: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            loc = self._locate_element_sync(page, selector_or_label, kind="fill")
            self._animate_locator_sync(page, loc, "typing", f"FILL: {selector_or_label[:18]}")
            loc.fill(value)
            self._last_action = f"Filled '{selector_or_label}'"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {"filled": selector_or_label, "length": len(value)}

        return self._run_on_worker(_op)

    def press_key(self, key: str, selector_or_label: str | None = "") -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            if selector_or_label and selector_or_label.strip():
                loc = self._locate_element_sync(page, selector_or_label, kind="input")
                loc.press(key)
            else:
                page.keyboard.press(key)
            try:
                page.wait_for_load_state("domcontentloaded", timeout=2000)
            except Exception:
                pass
            return {"pressed": key, "url": redact_browser_secrets(page.url)}

        return self._run_on_worker(_op)

    def scroll(self, direction: str = "down", amount: int = 500) -> dict[str, Any]:
        dir_low = (direction or "down").strip().lower()

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "moving", f"SCROLL: {dir_low.upper()}")
            if dir_low == "top":
                page.evaluate("() => window.scrollTo(0, 0)")
                dy = 0
            elif dir_low == "bottom":
                page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
                dy = 0
            else:
                dy = abs(int(amount)) * (-1 if dir_low == "up" else 1)
                page.mouse.wheel(0, dy)
            self._last_action = f"Scrolled {dir_low}"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {"scrolled": dir_low, "delta_y": dy}

        return self._run_on_worker(_op)

    def read_page(self, max_chars: int = 8000) -> dict[str, Any]:
        limit = max(200, min(int(max_chars), 50000))

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            try:
                raw_text = page.inner_text("body")
            except Exception:
                raw_text = page.content()
            cleaned = redact_browser_secrets(raw_text or "").strip()
            truncated = len(cleaned) > limit
            return {
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
                "text": cleaned[:limit],
                "truncated": truncated,
            }

        return self._run_on_worker(_op)

    def find_text(self, query: str) -> dict[str, Any]:
        needle = (query or "").strip()
        if not needle:
            raise BrowserError("Search query cannot be empty.")

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            body = redact_browser_secrets(page.inner_text("body") or "")
            lines = [ln.strip() for ln in body.splitlines() if needle.lower() in ln.lower()]
            return {
                "query": needle,
                "found": len(lines) > 0,
                "match_count": len(lines),
                "snippets": lines[:15],
            }

        return self._run_on_worker(_op)

    def extract_links(self, max_links: int = 50, filter_text: str = "") -> dict[str, Any]:
        limit = max(1, min(int(max_links), 200))
        flt = (filter_text or "").strip().lower()

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            raw_links = page.evaluate(
                """() => Array.from(document.querySelectorAll('a[href]')).map(a => ({
                    text: (a.innerText || a.textContent || '').trim(),
                    href: a.href || ''
                }))"""
            )
            results: list[dict[str, str]] = []
            seen: set[str] = set()
            for item in raw_links or []:
                href = str(item.get("href", "")).strip()
                text = str(item.get("text", "")).strip()
                if not href or href in seen:
                    continue
                try:
                    safe_href = validate_browser_url(href)
                except BrowserSecurityError:
                    continue
                if flt and flt not in text.lower() and flt not in safe_href.lower():
                    continue
                seen.add(safe_href)
                results.append({"text": redact_browser_secrets(text), "url": redact_browser_secrets(safe_href)})
                if len(results) >= limit:
                    break
            return {"url": redact_browser_secrets(page.url), "links": results, "count": len(results)}

        return self._run_on_worker(_op)

    def take_screenshot(self, output_path: Path, full_page: bool = False) -> dict[str, Any]:
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            page.screenshot(path=str(target), full_page=bool(full_page))
            self._last_screenshot_path = str(target)
            return {
                "screenshot_path": str(target),
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
            }

        return self._run_on_worker(_op)

    def go_back(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            page.go_back(wait_until="domcontentloaded")
            return {"url": redact_browser_secrets(page.url), "title": page.title() or ""}

        return self._run_on_worker(_op)

    def go_forward(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            page.go_forward(wait_until="domcontentloaded")
            self._last_action = "Navigated forward"
            return {"url": redact_browser_secrets(page.url), "title": page.title() or ""}

        return self._run_on_worker(_op)

    def refresh(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "waiting", "REFRESHING")
            page.reload(wait_until="domcontentloaded")
            self._last_action = "Refreshed page"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {"url": redact_browser_secrets(page.url), "title": page.title() or ""}

        return self._run_on_worker(_op)

    def move_pointer(self, x: float, y: float) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            cx, cy = self._clamp_viewport(x, y)
            self._animate_pointer_sync(page, cx, cy, "moving", f"MOVE ({int(cx)},{int(cy)})")
            page.mouse.move(cx, cy)
            self._last_action = f"Moved pointer to ({int(cx)}, {int(cy)})"
            return {"x": cx, "y": cy, "csp_fallback": self._csp_fallback}

        return self._run_on_worker(_op)

    def click_at(self, x: float, y: float) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            cx, cy = self._clamp_viewport(x, y)
            self._animate_pointer_sync(page, cx, cy, "clicking", f"CLICK ({int(cx)},{int(cy)})")
            page.mouse.click(cx, cy)
            try:
                page.wait_for_load_state("domcontentloaded", timeout=2500)
            except Exception:
                pass
            self._last_action = f"Clicked viewport ({int(cx)}, {int(cy)})"
            self._animate_pointer_sync(page, cx, cy, "idle", "READY")
            return {
                "x": cx,
                "y": cy,
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
            }

        return self._run_on_worker(_op)

    def get_page_title(self) -> str:
        def _op() -> str:
            page = self._active_page_sync()
            return page.title() or ""

        return self._run_on_worker(_op)

    def get_current_url(self) -> str:
        def _op() -> str:
            page = self._active_page_sync()
            return redact_browser_secrets(page.url)

        return self._run_on_worker(_op)


_SHARED_ENGINE_LOCK = threading.Lock()
_SHARED_ENGINE: BrowserEngine | None = None


def get_shared_browser_engine() -> BrowserEngine:
    """Return the process-wide shared BrowserEngine instance (visible mode by default)."""
    global _SHARED_ENGINE
    with _SHARED_ENGINE_LOCK:
        if _SHARED_ENGINE is None:
            _SHARED_ENGINE = BrowserEngine(headless=False)
        return _SHARED_ENGINE
