"""Thread-safe Playwright Chromium automation engine for ZETRO."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import queue
import threading
from typing import Any, Callable

from browser.adapters import (
    BrowserAdapterError,
    detect_available_adapters,
    get_browser_adapter,
)
from browser.observer import observe_page_sync
from browser.pointer import (
    SPEED_DURATION_MS,
    get_pointer_init_script,
    remove_pointer_overlay,
    update_pointer_overlay,
)
from browser.screenshot import ScreenshotArtifact, ScreenshotEngine
from browser.security import (
    BrowserSecurityError,
    is_destructive_guess_target,
    redact_browser_secrets,
    validate_browser_url,
)
from browser.vision import analyze_screenshot, find_visual_target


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
    browser_type: str = "chromium"
    session_name: str = "default"
    observation_mode: str = "DOM+AX"
    detected_elements_count: int = 0
    recovery_attempts: int = 0


class BrowserEngine:
    """Manages a dedicated visible Playwright browser session on a thread-safe worker."""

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
        browser_type: str = "chromium",
        session_name: str = "default",
        profile_dir: str = "",
        cdp_url: str = "",
        vision_enabled: bool = True,
        ocr_enabled: bool = True,
    ) -> None:
        self._headless = bool(headless)
        self._default_timeout_ms = max(2000, int(default_timeout_ms))
        self._executable_path = (executable_path or "").strip()
        self._pointer_enabled = bool(pointer_enabled)
        self._pointer_speed = (pointer_speed or "normal").lower()
        if self._pointer_speed not in SPEED_DURATION_MS:
            self._pointer_speed = "normal"
        self._browser_type = (browser_type or "chromium").strip().lower()
        self._session_name = (session_name or "default").strip() or "default"
        self._profile_dir = (profile_dir or "").strip()
        self._cdp_url = (cdp_url or "").strip()
        self._vision_enabled = bool(vision_enabled)
        self._ocr_enabled = bool(ocr_enabled)
        self._show_click_effects = True
        self._show_pointer_trail = True
        self._screenshots = ScreenshotEngine(
            max_width=self.VIEWPORT_WIDTH,
            max_height=self.VIEWPORT_HEIGHT,
        )
        self._logger = logging.getLogger("zetro.browser.engine")

        self._lock = threading.RLock()
        self._cmd_queue: queue.Queue[tuple[Callable[[], Any], Future[Any]] | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None

        # Playwright objects (accessed strictly inside _worker_thread)
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._owns_browser: bool = True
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
        self._observation_mode: str = "DOM+AX"
        self._detected_elements_count: int = 0
        self._recovery_attempts: int = 0

    @property
    def headless(self) -> bool:
        return self._headless

    @property
    def screenshot_engine(self) -> ScreenshotEngine:
        return self._screenshots

    def capture_viewport_screenshot(self, action_step: str = "manual") -> ScreenshotArtifact:
        def _op() -> ScreenshotArtifact:
            page = self._active_page_sync()
            art = self._screenshots.capture_sync(
                page,
                session_id=self._session_name,
                tab_id=max(0, self._active_idx),
                action_step=action_step,
            )
            self._last_screenshot_path = art.file_path
            return art

        return self._run_on_worker(_op)

    def set_pointer_effects(
        self,
        *,
        show_click_effects: bool | None = None,
        show_trail: bool | None = None,
    ) -> None:
        if show_click_effects is not None:
            self._show_click_effects = bool(show_click_effects)
        if show_trail is not None:
            self._show_pointer_trail = bool(show_trail)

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
        if self._owns_browser:
            for page in list(self._pages):
                try:
                    if not page.is_closed():
                        page.close()
                except Exception:
                    pass
        self._pages.clear()
        self._active_idx = -1
        objs = (self._context, self._browser, self._pw) if self._owns_browser else (self._pw,)
        for obj in objs:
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
        self._owns_browser = True

    def _ensure_session_sync(self, headless: bool | None = None) -> Any:
        if headless is not None and self._browser is not None and headless != self._headless:
            # Mode changed -> restart cleanly
            self._shutdown_playwright_sync()
            self._headless = bool(headless)
        elif headless is not None:
            self._headless = bool(headless)

        if self._browser is None or (self._context is None) or (self._browser is not None and not self._browser.is_connected()):
            self._shutdown_playwright_sync()
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise BrowserError(
                    "Playwright is not installed. Run: pip install playwright && playwright install chromium"
                ) from exc

            try:
                self._pw = sync_playwright().start()
                adapter = get_browser_adapter(self._browser_type)
                browser, context, owns = adapter.launch(
                    self._pw,
                    headless=self._headless,
                    executable_path=self._executable_path,
                    profile_dir=self._profile_dir,
                    cdp_url=self._cdp_url,
                    viewport={"width": self.VIEWPORT_WIDTH, "height": self.VIEWPORT_HEIGHT},
                )
                self._browser = browser
                self._context = context
                self._owns_browser = owns
                self._context.add_init_script(get_pointer_init_script())
                self._context.set_default_timeout(self._default_timeout_ms)
                existing_pages = list(getattr(self._context, "pages", []) or [])
                self._pages = [p for p in existing_pages if not p.is_closed()] if not owns else []
                self._active_idx = 0 if self._pages else -1
            except BrowserAdapterError as exc:
                self._shutdown_playwright_sync()
                raise BrowserError(str(exc)) from exc
            except Exception as exc:
                self._shutdown_playwright_sync()
                raise BrowserError(f"Failed to launch {self._browser_type} ({type(exc).__name__}): {exc}") from exc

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
                browser_type=self._browser_type,
                session_name=self._session_name,
                observation_mode=self._observation_mode,
                detected_elements_count=self._detected_elements_count,
                recovery_attempts=self._recovery_attempts,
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
            browser_type=self._browser_type,
            session_name=self._session_name,
            observation_mode=self._observation_mode,
            detected_elements_count=self._detected_elements_count,
            recovery_attempts=self._recovery_attempts,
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
        if state in {"moving", "hovering"}:
            try:
                page.mouse.move(cx, cy)
            except Exception:
                pass
        ok = update_pointer_overlay(
            page,
            x=cx,
            y=cy,
            state=state,
            label=label,
            speed=self._pointer_speed,
            box=box,
            show_click_effects=self._show_click_effects,
            show_trail=self._show_pointer_trail,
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
            if self._pointer_enabled:
                mid_x = (self._pointer_x + tx) / 2.0
                mid_y = (self._pointer_y + ty) / 2.0
                self._animate_pointer_sync(page, mid_x, mid_y, "moving", "MOVING")
                page.wait_for_timeout(45)
                self._animate_pointer_sync(page, tx, ty, "hovering", f"HOVER: {label[:16]}", box=box)
                page.wait_for_timeout(55)
            self._animate_pointer_sync(page, tx, ty, state, label, box=box)
        else:
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, state, label)

    _GENERIC_SEARCH_TERMS: frozenset[str] = frozenset(
        {"search", "searchbox", "search box", "search input", "search query", "search youtube", "query"}
    )
    _KNOWN_SEARCH_SELECTORS: tuple[str, ...] = (
        "ytd-searchbox input#search",
        "input[name='search_query']",
        "input#search",
        "textarea[name='q']",
        "input[name='q']",
        "input[type='search']",
        "input[role='searchbox']",
        "input[role='combobox']",
    )

    def _filter_visible_enabled_sync(
        self,
        loc: Any,
        *,
        require_enabled: bool = True,
    ) -> list[int]:
        try:
            cnt = loc.count()
        except Exception:
            return []
        valid: list[int] = []
        for i in range(min(cnt, 10)):
            item = loc.nth(i)
            try:
                if not item.is_visible():
                    continue
                if require_enabled and not item.is_enabled():
                    continue
                valid.append(i)
            except Exception:
                continue
        return valid

    def _inspect_elements_sync(self, page: Any) -> dict[str, Any]:
        """Return structured metadata for visible interactive elements and best search selector."""
        raw = page.evaluate(
            """() => {
              const isVis = (el) => {
                const st = window.getComputedStyle(el);
                if (!st || st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
                const r = el.getBoundingClientRect();
                return r.width > 0 && r.height > 0;
              };
              const getLabel = (el) => {
                if (el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
                if (el.id) {
                  const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
                  if (lbl) return (lbl.innerText || '').trim();
                }
                const parentLbl = el.closest('label');
                if (parentLbl) return (parentLbl.innerText || '').trim();
                return '';
              };
              const buildSelector = (el) => {
                const tag = el.tagName.toLowerCase();
                if (el.id) return `${tag}#${CSS.escape(el.id)}`;
                if (el.getAttribute('name')) return `${tag}[name="${el.getAttribute('name')}"]`;
                if (el.getAttribute('aria-label')) return `${tag}[aria-label="${el.getAttribute('aria-label')}"]`;
                if (el.getAttribute('placeholder')) return `${tag}[placeholder="${el.getAttribute('placeholder')}"]`;
                return tag;
              };
              const nodes = Array.from(document.querySelectorAll(
                'input, textarea, select, button, a[href], [role="searchbox"], [role="textbox"], [role="combobox"], [role="button"]'
              ));
              const items = [];
              for (const el of nodes) {
                if (items.length >= 60) break;
                const vis = isVis(el);
                if (!vis) continue;
                const tag = el.tagName.toLowerCase();
                const typeAttr = (el.getAttribute('type') || '').toLowerCase();
                if (tag === 'input' && typeAttr === 'hidden') continue;
                const label = getLabel(el);
                const ph = (el.getAttribute('placeholder') || '').trim();
                const role = (el.getAttribute('role') || (tag === 'button' ? 'button' : (tag === 'a' ? 'link' : (typeAttr === 'search' ? 'searchbox' : (tag === 'input' || tag === 'textarea' ? 'textbox' : tag))))).trim();
                const accName = (label || el.innerText || el.getAttribute('title') || ph || '').trim().slice(0, 80);
                items.push({
                  tag,
                  role,
                  accessible_name: accName,
                  label,
                  placeholder: ph,
                  element_type: typeAttr || tag,
                  visible: true,
                  enabled: !el.disabled,
                  selector: buildSelector(el),
                  name_attr: (el.getAttribute('name') || '').trim(),
                  id_attr: (el.id || '').trim()
                });
              }
              return { ready_state: document.readyState, elements: items };
            }"""
        )
        elements = list((raw or {}).get("elements") or [])
        search_candidates: list[dict[str, Any]] = []
        for el in elements:
            if not el.get("enabled", True):
                continue
            tag = str(el.get("tag", ""))
            role = str(el.get("role", "")).lower()
            el_type = str(el.get("element_type", "")).lower()
            if tag not in {"input", "textarea"} and role not in {"searchbox", "combobox", "textbox"}:
                continue
            if el_type in {"checkbox", "radio", "submit", "button", "hidden", "file"}:
                continue
            blob = " ".join(
                str(el.get(k, "")).lower()
                for k in ("role", "accessible_name", "label", "placeholder", "name_attr", "id_attr", "selector")
            )
            score = 0
            if role in {"searchbox", "combobox"} or el_type == "search":
                score += 4
            if any(tok in blob for tok in ("search", "search_query", "query", "q")):
                score += 3
            if score > 0:
                search_candidates.append({**el, "_score": score})

        search_candidates.sort(key=lambda c: c.get("_score", 0), reverse=True)
        for c in search_candidates:
            c.pop("_score", None)
        best_search = search_candidates[0]["selector"] if search_candidates else ""
        return {
            "url": redact_browser_secrets(page.url),
            "title": page.title() or "",
            "ready_state": str((raw or {}).get("ready_state", "")),
            "element_count": len(elements),
            "elements": elements,
            "search_selector": best_search,
            "search_candidates": search_candidates,
        }

    def set_browser_type(self, browser_type: str) -> None:
        cleaned = (browser_type or "chromium").strip().lower()
        try:
            get_browser_adapter(cleaned)  # validate without silently switching
        except BrowserAdapterError as exc:
            raise BrowserError(str(exc)) from exc
        if cleaned != self._browser_type:
            self.close()
            self._browser_type = cleaned

    def set_session_config(
        self,
        *,
        session_name: str = "default",
        profile_dir: str = "",
        cdp_url: str = "",
    ) -> None:
        self._session_name = (session_name or "default").strip() or "default"
        self._profile_dir = (profile_dir or "").strip()
        self._cdp_url = (cdp_url or "").strip()

    @staticmethod
    def list_available_browsers() -> list[dict[str, Any]]:
        return [info.__dict__ for info in detect_available_adapters()]

    def observe_page(
        self,
        *,
        include_vision: bool = False,
        run_ocr: bool = False,
    ) -> dict[str, Any]:
        if include_vision and not self._vision_enabled:
            raise BrowserError("Vision observation requested, but vision_enabled is disabled in configuration.")

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            art = None
            if include_vision:
                art = self._screenshots.capture_sync(
                    page,
                    session_id=self._session_name,
                    tab_id=max(0, self._active_idx),
                    action_step="observe",
                )
            obs = observe_page_sync(
                page,
                include_vision=bool(include_vision),
                run_ocr=bool(run_ocr and self._ocr_enabled),
                screenshot_path=art.file_path if art is not None else None,
            )
            if include_vision and not obs.screenshot_path:
                raise BrowserError("Vision observation failed: could not capture browser screenshot.")
            self._observation_mode = obs.observation_mode
            self._detected_elements_count = len(obs.elements)
            if obs.screenshot_path:
                self._last_screenshot_path = obs.screenshot_path
            self._last_action = f"Observed page ({obs.observation_mode}, {len(obs.elements)} elements)"
            out = obs.to_dict()
            if art is not None:
                out["screenshot_meta"] = art.to_dict()
            return out

        return self._run_on_worker(_op)

    def inspect_page(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            try:
                page.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass
            info = self._inspect_elements_sync(page)
            # Dynamic SPA/WebComponents (e.g. YouTube) may mount searchbox shortly after domcontentloaded
            for _ in range(3):
                if info.get("search_selector"):
                    break
                page.wait_for_timeout(550)
                info = self._inspect_elements_sync(page)
            self._last_action = f"Inspected {info['element_count']} visible elements"
            return info

        return self._run_on_worker(_op)

    def _locate_element_sync(
        self,
        page: Any,
        query: str,
        *,
        kind: str = "click",
        role: str = "",
        exact: bool = False,
    ) -> Any:
        """Robust element resolution: role -> label -> placeholder -> CSS/page selectors -> visible inspection."""
        target = (query or "").strip()
        if not target:
            raise BrowserError("Element selector or text cannot be empty.")

        low_target = target.lower()
        is_generic_search = low_target in self._GENERIC_SEARCH_TERMS
        is_input_kind = kind in {"input", "type", "fill"}
        looks_css = any(ch in target for ch in ("#", ".", "[", "=", ">", ":")) or target in {
            "input",
            "textarea",
            "button",
            "a",
            "select",
        }

        candidates: list[tuple[str, Any]] = []
        if role and role.strip():
            candidates.append((f"role={role}", page.get_by_role(role.strip(), name=target, exact=exact)))

        if is_input_kind:
            # A. Accessible role and name
            for r_name in ("searchbox", "textbox", "combobox"):
                candidates.append((f"role={r_name}", page.get_by_role(r_name, name=target, exact=exact)))
                if is_generic_search:
                    for alias in ("Search", "Search YouTube", "Search query"):
                        if alias.lower() != low_target:
                            candidates.append((f"role={r_name}[{alias}]", page.get_by_role(r_name, name=alias, exact=False)))
            # B. Accessible labels
            candidates.append(("label", page.get_by_label(target, exact=exact)))
            if is_generic_search:
                for alias in ("Search", "Search YouTube", "Search query"):
                    if alias.lower() != low_target:
                        candidates.append((f"label[{alias}]", page.get_by_label(alias, exact=False)))
            # C. Placeholder attributes
            candidates.append(("placeholder", page.get_by_placeholder(target, exact=exact)))
            if is_generic_search:
                for alias in ("Search", "Search YouTube", "Search query"):
                    if alias.lower() != low_target:
                        candidates.append((f"placeholder[{alias}]", page.get_by_placeholder(alias, exact=False)))
            # D. CSS / known search selectors
            if looks_css:
                candidates.insert(0, ("css", page.locator(target)))
            if is_generic_search:
                for sel in self._KNOWN_SEARCH_SELECTORS:
                    candidates.append((f"known_css:{sel}", page.locator(sel)))
        else:
            if looks_css:
                candidates.append(("css", page.locator(target)))
            candidates.append(("role=button", page.get_by_role("button", name=target, exact=exact)))
            candidates.append(("role=link", page.get_by_role("link", name=target, exact=exact)))
            candidates.append(("role=searchbox", page.get_by_role("searchbox", name=target, exact=exact)))
            candidates.append(("role=combobox", page.get_by_role("combobox", name=target, exact=exact)))
            candidates.append(("role=textbox", page.get_by_role("textbox", name=target, exact=exact)))
            candidates.append(("text", page.get_by_text(target, exact=exact)))
            if is_generic_search:
                for sel in self._KNOWN_SEARCH_SELECTORS:
                    candidates.append((f"known_css:{sel}", page.locator(sel)))

        if not looks_css and not any(s == "css" for s, _ in candidates):
            candidates.append(("css", page.locator(target)))

        for strategy, loc in candidates:
            vis_indices = self._filter_visible_enabled_sync(loc, require_enabled=True)
            if len(vis_indices) == 1:
                return loc.nth(vis_indices[0])
            if len(vis_indices) > 1:
                # For generic search fallback or multi-selector CSS, check if first visible input is focused/unique
                if strategy.startswith("known_css:"):
                    return loc.nth(vis_indices[0])
                raise BrowserError(
                    f"Ambiguous element '{target}' ({len(vis_indices)} visible matches via {strategy}). Provide a more specific label, role, or selector."
                )

        # E. Inspect visible input elements and determine best candidate when looking for a search input
        if is_input_kind and is_generic_search:
            insp = self._inspect_elements_sync(page)
            search_cands = insp.get("search_candidates") or []
            if len(search_cands) == 1:
                sel = search_cands[0]["selector"]
                loc = page.locator(sel)
                vis = self._filter_visible_enabled_sync(loc, require_enabled=True)
                if len(vis) >= 1:
                    return loc.nth(vis[0])
            elif len(search_cands) > 1:
                raise BrowserError(
                    f"Ambiguous search inputs ({len(search_cands)} candidates): "
                    + ", ".join(c["selector"] for c in search_cands[:4])
                )

        # F. Nested frames fallback (if element lives inside a child iframe)
        for frame in getattr(page, "frames", [])[1:]:
            try:
                f_loc = frame.locator(target) if looks_css else frame.get_by_text(target, exact=exact)
                f_vis = self._filter_visible_enabled_sync(f_loc, require_enabled=True)
                if len(f_vis) == 1:
                    return f_loc.nth(f_vis[0])
            except Exception:
                continue

        raise BrowserError(f"Element not found: '{target}'.")

    def _locate_with_recovery_sync(
        self,
        page: Any,
        query: str,
        *,
        kind: str = "click",
        role: str = "",
        exact: bool = False,
        max_retries: int = 2,
    ) -> Any:
        """Locate an element with bounded recovery: screenshot + inspect + brief wait + retry."""
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return self._locate_element_sync(page, query, kind=kind, role=role, exact=exact)
            except BrowserError as exc:
                last_exc = exc
                if "Ambiguous element" in str(exc) or attempt >= max_retries:
                    break
                # Recovery step: capture URL, diagnostic screenshot, inspect, wait briefly
                try:
                    import tempfile
                    shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
                    shot_dir.mkdir(parents=True, exist_ok=True)
                    diag_shot = shot_dir / "recovery_diag.png"
                    page.screenshot(path=str(diag_shot))
                    self._last_screenshot_path = str(diag_shot)
                except Exception:
                    pass
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=1500)
                except Exception:
                    pass
                page.wait_for_timeout(450)

        try:
            insp = self._inspect_elements_sync(page)
            diag = f" (url={insp.get('url', '')}, visible_elements={insp.get('element_count', 0)}, screenshot={self._last_screenshot_path or 'none'})"
        except Exception:
            diag = ""
        raise BrowserError(f"{last_exc}{diag}")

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
                browser_type=self._browser_type,
                session_name=self._session_name,
                observation_mode=self._observation_mode,
                detected_elements_count=self._detected_elements_count,
                recovery_attempts=self._recovery_attempts,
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
            current = (page.url or "").rstrip("/")
            target_norm = clean_url.rstrip("/")
            if current and current != "about:blank" and current == target_norm:
                return {
                    "url": redact_browser_secrets(page.url),
                    "title": page.title() or "",
                    "active_tab_id": self._active_idx,
                    "already_on_page": True,
                }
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
            try:
                loc = self._locate_with_recovery_sync(page, selector_or_text, kind="click", role=role, exact=exact)
                self._animate_locator_sync(page, loc, "clicking", f"CLICK: {selector_or_text[:18]}")
                loc.click()
            except BrowserError as dom_err:
                if not self._vision_enabled or "Ambiguous element" in str(dom_err):
                    raise
                # Stage 3 Vision + OCR fallback: fresh screenshot -> OCR/region match -> viewport click
                self._recovery_attempts += 1
                obs = observe_page_sync(page, include_vision=True, run_ocr=self._ocr_enabled)
                if obs.screenshot_path:
                    self._last_screenshot_path = obs.screenshot_path
                self._observation_mode = obs.observation_mode
                self._detected_elements_count = len(obs.elements)
                vis_hit = find_visual_target(selector_or_text, obs.vision)
                if vis_hit is None:
                    raise dom_err
                cx, cy = self._clamp_viewport(float(vis_hit["cx"]), float(vis_hit["cy"]))
                self._animate_pointer_sync(page, cx, cy, "clicking", f"VIS-CLICK: {selector_or_text[:14]}")
                page.mouse.click(cx, cy)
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

    def type_text(
        self,
        selector_or_label: str | None,
        text: str,
        clear_first: bool = False,
    ) -> dict[str, Any]:
        target_str = (selector_or_label or "").strip()

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            if target_str:
                loc = self._locate_with_recovery_sync(page, target_str, kind="type")
                self._animate_locator_sync(page, loc, "typing", f"TYPE: {target_str[:18]}")
                loc.click()
                if clear_first:
                    loc.fill("")
                loc.type(text)
                used = target_str
            else:
                # Type into the currently focused, validated input element
                focused_info = page.evaluate(
                    """() => {
                      const el = document.activeElement;
                      if (!el) return null;
                      const tag = el.tagName.toLowerCase();
                      const role = (el.getAttribute('role') || '').toLowerCase();
                      const editable = tag === 'input' || tag === 'textarea' || el.isContentEditable || ['textbox', 'searchbox', 'combobox'].includes(role);
                      if (!editable || el.disabled) return null;
                      const r = el.getBoundingClientRect();
                      return { x: r.left + r.width / 2, y: r.top + r.height / 2, width: r.width, height: r.height, tag };
                    }"""
                )
                if not focused_info:
                    raise BrowserError(
                        "No focused input element. Click or focus an input field before calling browser_type without a target."
                    )
                self._animate_pointer_sync(
                    page,
                    float(focused_info["x"]),
                    float(focused_info["y"]),
                    "typing",
                    "TYPING",
                    box=focused_info,
                )
                if clear_first:
                    page.keyboard.press("Control+A")
                    page.keyboard.press("Backspace")
                page.keyboard.type(text)
                used = f"focused:{focused_info['tag']}"

            self._last_action = f"Typed into '{used}'"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {"typed_into": used, "length": len(text)}

        return self._run_on_worker(_op)

    def fill(self, selector_or_label: str, value: str) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            loc = self._locate_with_recovery_sync(page, selector_or_label, kind="fill")
            self._animate_locator_sync(page, loc, "typing", f"FILL: {selector_or_label[:18]}")
            loc.fill(value)
            self._last_action = f"Filled '{selector_or_label}'"
            self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
            return {"filled": selector_or_label, "length": len(value)}

        return self._run_on_worker(_op)

    def press_key(self, key: str, selector_or_label: str | None = "") -> dict[str, Any]:
        norm_key = "Enter" if (key or "").strip().lower() == "enter" else (key or "").strip()
        if not norm_key:
            raise BrowserError("Key name cannot be empty.")

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            if selector_or_label and selector_or_label.strip():
                loc = self._locate_with_recovery_sync(page, selector_or_label, kind="input")
                loc.press(norm_key)
            else:
                page.keyboard.press(norm_key)
            if norm_key in {"Enter", "Return"}:
                page.wait_for_timeout(300)
            try:
                page.wait_for_load_state("domcontentloaded", timeout=4000)
            except Exception:
                pass
            self._last_action = f"Pressed key '{norm_key}'"
            return {
                "pressed": norm_key,
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
            }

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
                """() => Array.from(document.querySelectorAll('a[href]')).map(a => {
                    const st = window.getComputedStyle(a);
                    const r = a.getBoundingClientRect();
                    const visible = Boolean(st && st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0);
                    const inNav = Boolean(a.closest('header, nav, footer, [role="banner"], [role="navigation"], ytd-masthead'));
                    const inMain = Boolean(a.closest('main, [role="main"], #contents, #results, article, ol, ul, .results'));
                    const isAd = Boolean(a.closest('[data-ad], [aria-label*="Sponsored" i], .ad-showing, ytd-ad-slot-renderer'));
                    return {
                        text: (a.innerText || a.textContent || '').trim(),
                        href: a.href || '',
                        visible,
                        in_nav: inNav,
                        in_main: inMain,
                        is_ad: isAd,
                        area: r.width * r.height
                    };
                })"""
            )
            results: list[dict[str, Any]] = []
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
                results.append(
                    {
                        "text": redact_browser_secrets(text),
                        "url": redact_browser_secrets(safe_href),
                        "visible": bool(item.get("visible", True)),
                        "in_nav": bool(item.get("in_nav", False)),
                        "in_main": bool(item.get("in_main", False)),
                        "is_ad": bool(item.get("is_ad", False)),
                        "area": float(item.get("area", 0.0)),
                    }
                )
                if len(results) >= limit:
                    break

            from urllib.parse import urlparse
            cur_origin = f"{urlparse(page.url).scheme}://{urlparse(page.url).netloc}".rstrip("/")
            non_ad_visible = [r for r in results if r["visible"] and not r["is_ad"] and not r["in_nav"] and r["text"]]
            _chrome_tokens = ("signin", "sign-in", "login", "log-in", "accounts.google", "policies.", "/policies/", "/terms", "/privacy", "support.", "/help", "about.")
            content_links = [
                r
                for r in non_ad_visible
                if r["url"].rstrip("/") != cur_origin
                and not any(tok in r["url"].lower() for tok in _chrome_tokens)
                and not any(tok in r["text"].lower() for tok in ("sign in", "log in", "terms of service", "privacy policy", "skip navigation", "youtube home"))
            ]
            content_links.sort(key=lambda r: (1 if r["in_main"] else 0, 1 if r["area"] >= 4000 else 0), reverse=True)
            if not content_links:
                page.wait_for_timeout(900)
                raw_links2 = page.evaluate(
                    """() => Array.from(document.querySelectorAll('a[href]')).map(a => {
                        const st = window.getComputedStyle(a);
                        const r = a.getBoundingClientRect();
                        const visible = Boolean(st && st.display !== 'none' && st.visibility !== 'hidden' && r.width > 0 && r.height > 0);
                        const inNav = Boolean(a.closest('header, nav, footer, [role="banner"], [role="navigation"], ytd-masthead'));
                        const inMain = Boolean(a.closest('main, [role="main"], #contents, #results, article, ol, ul, .results'));
                        const isAd = Boolean(a.closest('[data-ad], [aria-label*="Sponsored" i], .ad-showing, ytd-ad-slot-renderer'));
                        return { text: (a.innerText || a.textContent || '').trim(), href: a.href || '', visible, in_nav: inNav, in_main: inMain, is_ad: isAd, area: r.width * r.height };
                    })"""
                )
                for item in raw_links2 or []:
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
                    results.append({"text": redact_browser_secrets(text), "url": redact_browser_secrets(safe_href), "visible": bool(item.get("visible", True)), "in_nav": bool(item.get("in_nav", False)), "in_main": bool(item.get("in_main", False)), "is_ad": bool(item.get("is_ad", False)), "area": float(item.get("area", 0.0))})
                    if len(results) >= limit:
                        break
                non_ad_visible = [r for r in results if r["visible"] and not r["is_ad"] and not r["in_nav"] and r["text"]]
                content_links = [
                    r for r in non_ad_visible
                    if r["url"].rstrip("/") != cur_origin
                    and not any(tok in r["url"].lower() for tok in _chrome_tokens)
                    and not any(tok in r["text"].lower() for tok in ("sign in", "log in", "terms of service", "privacy policy", "skip navigation", "youtube home"))
                ]
                content_links.sort(key=lambda r: (1 if r["in_main"] else 0, 1 if r["area"] >= 4000 else 0), reverse=True)
            ranked = content_links or non_ad_visible or [r for r in results if not r["is_ad"]] or results
            payload: dict[str, Any] = {
                "url": redact_browser_secrets(page.url),
                "links": [{"text": r["text"], "url": r["url"]} for r in results],
                "count": len(results),
                "first_link": ranked[0]["url"] if ranked else "",
                "first_result_link": ranked[0]["url"] if ranked else "",
            }
            for idx, r in enumerate(ranked[:5], start=1):
                payload[f"link_{idx}"] = r["url"]
            return payload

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

    def get_focused_context(self) -> dict[str, Any]:
        """Inspect the active page and focused element for context-aware permission checks."""
        if self._browser is None or not self._browser.is_connected():
            return {"running": False, "is_search_box": False}

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            info = page.evaluate(
                """() => {
                  const el = document.activeElement;
                  if (!el) return { focused_tag: '' };
                  const tag = (el.tagName || '').toLowerCase();
                  const typeAttr = (el.getAttribute('type') || '').toLowerCase();
                  const nameAttr = (el.getAttribute('name') || '').toLowerCase();
                  const idAttr = (el.id || '').toLowerCase();
                  const roleAttr = (el.getAttribute('role') || '').toLowerCase();
                  const ariaLabel = (el.getAttribute('aria-label') || '').toLowerCase();
                  const ph = (el.getAttribute('placeholder') || '').toLowerCase();
                  const form = el.closest('form');
                  const formAction = form ? (form.getAttribute('action') || '').toLowerCase() : '';
                  const blob = [nameAttr, idAttr, roleAttr, ariaLabel, ph, formAction].join(' ');
                  const isInput = tag === 'input' || tag === 'textarea' || ['searchbox', 'combobox', 'textbox'].includes(roleAttr);
                  const hasSensitive = /password|passcode|pin|card|cvv|ssn|pay|checkout|purchase|order|delete|remove|login|signin|sign-in|message|comment|post/.test(blob);
                  const hasSearch = roleAttr === 'searchbox' || typeAttr === 'search' || ['q', 'search_query', 'query', 's'].includes(nameAttr) || /search/.test(blob);
                  return {
                    focused_tag: tag,
                    focused_type: typeAttr,
                    focused_name: nameAttr,
                    focused_id: idAttr,
                    focused_role: roleAttr,
                    focused_label: ariaLabel,
                    focused_placeholder: ph,
                    form_action: formAction,
                    is_search_box: Boolean(isInput && hasSearch && !hasSensitive)
                  };
                }"""
            )
            return {
                "running": True,
                "url": redact_browser_secrets(page.url),
                "title": page.title() or "",
                **(info or {}),
            }

        try:
            return self._run_on_worker(_op, timeout_s=5.0)
        except Exception:
            return {"running": False, "is_search_box": False}

    def get_media_state(self) -> dict[str, Any]:
        """Inspect visible HTML5 <video>/<audio> elements on the active page."""

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            state = page.evaluate(
                """() => {
                  const media = Array.from(document.querySelectorAll('video, audio')).filter(el => {
                    const st = window.getComputedStyle(el);
                    if (!st || st.display === 'none' || st.visibility === 'hidden') return false;
                    if (el.tagName.toLowerCase() === 'video') {
                      const r = el.getBoundingClientRect();
                      return r.width > 0 && r.height > 0;
                    }
                    return true;
                  });
                  if (!media.length) return { has_media: false, count: 0 };
                  const el = media[0];
                  const r = el.getBoundingClientRect();
                  return {
                    has_media: true,
                    count: media.length,
                    tag: el.tagName.toLowerCase(),
                    paused: Boolean(el.paused),
                    ended: Boolean(el.ended),
                    current_time: Number(el.currentTime || 0),
                    duration: Number.isFinite(el.duration) ? Number(el.duration) : 0,
                    ready_state: Number(el.readyState || 0),
                    muted: Boolean(el.muted),
                    x: r.left + r.width / 2,
                    y: r.top + r.height / 2,
                    width: r.width,
                    height: r.height
                  };
                }"""
            )
            return state or {"has_media": False, "count": 0}

        return self._run_on_worker(_op)

    def play_media(self, timeout_ms: int = 4000) -> dict[str, Any]:
        """Attempt and verify generic media playback without clicking already-playing players."""
        bound_ms = max(1000, min(int(timeout_ms), 15000))

        def _op() -> dict[str, Any]:
            page = self._active_page_sync()
            try:
                page.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass

            def _read_media() -> dict[str, Any]:
                return page.evaluate(
                    """() => {
                      const media = Array.from(document.querySelectorAll('video, audio')).filter(el => {
                        const st = window.getComputedStyle(el);
                        if (!st || st.display === 'none' || st.visibility === 'hidden') return false;
                        if (el.tagName.toLowerCase() === 'video') {
                          const r = el.getBoundingClientRect();
                          return r.width > 0 && r.height > 0;
                        }
                        return true;
                      });
                      if (!media.length) return { has_media: false };
                      const el = media[0];
                      const r = el.getBoundingClientRect();
                      return {
                        has_media: true,
                        tag: el.tagName.toLowerCase(),
                        paused: Boolean(el.paused),
                        ended: Boolean(el.ended),
                        current_time: Number(el.currentTime || 0),
                        ready_state: Number(el.readyState || 0),
                        x: r.left + r.width / 2,
                        y: r.top + r.height / 2,
                        width: r.width,
                        height: r.height
                      };
                    }"""
                ) or {"has_media": False}

            m0 = _read_media()
            if not m0.get("has_media"):
                raise BrowserError("No visible media player (<video>/<audio>) found on the page.")

            # 1. Check if already playing (never repeatedly click an already-playing player!)
            if not m0.get("paused") and not m0.get("ended"):
                t0 = float(m0.get("current_time", 0.0))
                page.wait_for_timeout(450)
                m1 = _read_media()
                t1 = float(m1.get("current_time", 0.0))
                if not m1.get("paused") and (t1 > t0 or t1 > 0):
                    self._last_action = "Verified active media playback"
                    return {
                        "playing": True,
                        "already_playing": True,
                        "verified": True,
                        "current_time": t1,
                        "url": redact_browser_secrets(page.url),
                    }

            # 2. Attempt play() via DOM API first, catching autoplay restriction
            autoplay_note = ""
            play_res = page.evaluate(
                """async () => {
                  const media = Array.from(document.querySelectorAll('video, audio')).filter(el => {
                    const st = window.getComputedStyle(el);
                    return st && st.display !== 'none' && st.visibility !== 'hidden';
                  });
                  if (!media.length) return { ok: false, error: 'no_media' };
                  try {
                    await media[0].play();
                    return { ok: true, error: '' };
                  } catch (err) {
                    return { ok: false, error: String(err && err.name ? err.name : err) };
                  }
                }"""
            )
            if isinstance(play_res, dict) and not play_res.get("ok"):
                autoplay_note = str(play_res.get("error", ""))

            # 3. If still paused, click a visible Play button or the media element once with ZETRO pointer
            m_chk = _read_media()
            if m_chk.get("paused"):
                clicked_btn = False
                for sel in ('button[aria-label*="Play" i]', 'button[title*="Play" i]', '[role="button"][aria-label*="Play" i]'):
                    loc = page.locator(sel)
                    vis = self._filter_visible_enabled_sync(loc, require_enabled=True)
                    if vis:
                        target_loc = loc.nth(vis[0])
                        self._animate_locator_sync(page, target_loc, "clicking", "PLAY MEDIA")
                        target_loc.click(timeout=1500)
                        clicked_btn = True
                        break
                if not clicked_btn and m_chk.get("width", 0) > 0:
                    cx, cy = self._clamp_viewport(float(m_chk["x"]), float(m_chk["y"]))
                    self._animate_pointer_sync(page, cx, cy, "clicking", "PLAY MEDIA")
                    page.mouse.click(cx, cy)

            # 4. Bounded poll to verify real playback advancement
            t_start = float(_read_media().get("current_time", 0.0))
            deadline_iters = max(2, bound_ms // 350)
            for _ in range(deadline_iters):
                page.wait_for_timeout(350)
                cur = _read_media()
                t_now = float(cur.get("current_time", 0.0))
                if not cur.get("paused") and (t_now > t_start or t_now > 0.05):
                    self._last_action = "Media playback verified"
                    self._animate_pointer_sync(page, self._pointer_x, self._pointer_y, "idle", "READY")
                    return {
                        "playing": True,
                        "already_playing": False,
                        "verified": True,
                        "current_time": t_now,
                        "url": redact_browser_secrets(page.url),
                    }

            final_state = _read_media()
            reason = f"Media playback failed to start within {bound_ms}ms (paused={final_state.get('paused')}, currentTime={final_state.get('current_time')})"
            if autoplay_note:
                reason += f"; autoplay/play() reported: {autoplay_note}"
            raise BrowserError(reason)

        return self._run_on_worker(_op, timeout_s=max(10.0, (bound_ms / 1000.0) + 5.0))


_SHARED_ENGINE_LOCK = threading.Lock()
_SHARED_ENGINE: BrowserEngine | None = None


def get_shared_browser_engine() -> BrowserEngine:
    """Return the process-wide shared BrowserEngine configured from ConfigManager."""
    global _SHARED_ENGINE
    with _SHARED_ENGINE_LOCK:
        if _SHARED_ENGINE is None:
            b_type = "chrome_profile"
            prof_dir = os.environ.get("ZETRO_CHROME_PROFILE_DIR", "")
            cdp_url = ""
            headless = False
            ptr_enabled = True
            ptr_speed = "normal"
            timeout_ms = 12000
            vis_enabled = True
            ocr_enabled = True
            try:
                from config.config_manager import ConfigManager

                cfg = ConfigManager().to_browser_settings()
                b_type = cfg.selected_browser or "chrome_profile"
                if b_type == "chromium":
                    b_type = "chrome_profile"
                prof_dir = cfg.profile_dir or os.environ.get("ZETRO_CHROME_PROFILE_DIR", "")
                cdp_url = cfg.cdp_url
                headless = not cfg.visible_browser_enabled
                ptr_enabled = cfg.agent_pointer_enabled
                ptr_speed = cfg.pointer_animation_speed
                timeout_ms = cfg.navigation_timeout_ms
                vis_enabled = cfg.vision_enabled
                ocr_enabled = cfg.ocr_enabled
            except Exception:
                pass
            _SHARED_ENGINE = BrowserEngine(
                headless=headless,
                default_timeout_ms=timeout_ms,
                pointer_enabled=ptr_enabled,
                pointer_speed=ptr_speed,
                browser_type=b_type,
                profile_dir=prof_dir,
                cdp_url=cdp_url,
                vision_enabled=vis_enabled,
                ocr_enabled=ocr_enabled,
            )
        return _SHARED_ENGINE
