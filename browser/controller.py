"""Dedicated BrowserController facade for ZETRO Phase 23.1.

Exposes validated browser navigation, viewport-restricted pointer/click
methods, and semantic element interaction backed by BrowserEngine.
Never controls the user's native Windows mouse or external applications.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any

from browser.engine import BrowserEngine, BrowserStatusSnapshot, get_shared_browser_engine


class BrowserController:
    """High-level controller for ZETRO's dedicated visible Chromium browser."""

    def __init__(self, engine: BrowserEngine | None = None) -> None:
        self._engine = engine or get_shared_browser_engine()

    @property
    def engine(self) -> BrowserEngine:
        return self._engine

    def status_snapshot(self) -> BrowserStatusSnapshot:
        return self._engine.status_snapshot()

    def open_browser(self, url: str = "", *, visible: bool = True) -> dict[str, Any]:
        return self._engine.open(headless=not bool(visible), url=url)

    def close_browser(self) -> dict[str, Any]:
        return self._engine.close()

    def navigate(self, url: str) -> dict[str, Any]:
        return self._engine.navigate(url)

    def new_tab(self, url: str = "") -> dict[str, Any]:
        return self._engine.new_tab(url=url)

    def close_tab(self, tab_id: int | None = -1) -> dict[str, Any]:
        return self._engine.close_tab(tab_id=tab_id)

    def switch_tab(self, tab_id: int) -> dict[str, Any]:
        return self._engine.switch_tab(tab_id=tab_id)

    def list_tabs(self) -> dict[str, Any]:
        return self._engine.list_tabs()

    def go_back(self) -> dict[str, Any]:
        return self._engine.go_back()

    def go_forward(self) -> dict[str, Any]:
        return self._engine.go_forward()

    def refresh_page(self) -> dict[str, Any]:
        return self._engine.refresh()

    def move_pointer(self, x: float, y: float) -> dict[str, Any]:
        return self._engine.move_pointer(x, y)

    def click(self, x: float, y: float) -> dict[str, Any]:
        return self._engine.click_at(x, y)

    def type_text(
        self,
        text: str,
        target: str | None = "",
        *,
        clear_first: bool = False,
    ) -> dict[str, Any]:
        return self._engine.type_text(
            selector_or_label=target or "",
            text=text,
            clear_first=clear_first,
        )

    def press_key(self, key: str, target: str = "") -> dict[str, Any]:
        return self._engine.press_key(key=key, selector_or_label=target)

    def scroll(self, direction: str = "down", amount: int = 500) -> dict[str, Any]:
        return self._engine.scroll(direction=direction, amount=amount)

    def read_page(self, max_chars: int = 8000) -> dict[str, Any]:
        return self._engine.read_page(max_chars=max_chars)

    def inspect_page(self) -> dict[str, Any]:
        return self._engine.inspect_page()

    def get_page_title(self) -> str:
        return self._engine.get_page_title()

    def get_current_url(self) -> str:
        return self._engine.get_current_url()

    def take_screenshot(self, output_path: str = "", full_page: bool = False) -> dict[str, Any]:
        if output_path.strip():
            target = Path(output_path).resolve()
        else:
            shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
            shot_dir.mkdir(parents=True, exist_ok=True)
            target = shot_dir / f"zetro_shot_{int(time.time() * 1000)}.png"
        return self._engine.take_screenshot(target, full_page=full_page)

    # Semantic browser interaction methods
    def click_element_by_role(self, role: str, name: str, *, exact: bool = False) -> dict[str, Any]:
        return self._engine.click(selector_or_text=name, role=role, exact=exact)

    def click_element_by_text(self, text: str, *, exact: bool = False) -> dict[str, Any]:
        return self._engine.click(selector_or_text=text, role="", exact=exact)

    def fill_input_by_label(self, label: str, value: str) -> dict[str, Any]:
        return self._engine.fill(selector_or_label=label, value=value)

    def find_text(self, query: str) -> dict[str, Any]:
        return self._engine.find_text(query=query)

    def extract_links(self, max_links: int = 50, filter_text: str = "") -> dict[str, Any]:
        return self._engine.extract_links(max_links=max_links, filter_text=filter_text)

    def extract_visible_text(self, max_chars: int = 8000) -> str:
        data = self._engine.read_page(max_chars=max_chars)
        return str(data.get("text", ""))
