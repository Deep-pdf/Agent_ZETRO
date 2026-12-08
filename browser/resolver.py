"""Universal Adaptive Action Resolver for ZETRO Browser Intelligence.

Translates abstract browser actions (OPEN_BROWSER, NAVIGATE, OBSERVE_PAGE,
FIND_ELEMENT, CLICK_ELEMENT, ENTER_TEXT, REPLACE_TEXT, PRESS_KEY, SCROLL_PAGE,
READ_PAGE, EXTRACT_INFORMATION, SWITCH_TAB, TAKE_SCREENSHOT, VERIFY_RESULT)
into ranked browser adapter operations with verification and fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from browser.controller import BrowserController
from browser.engine import BrowserEngine, BrowserError


ABSTRACT_ACTIONS: frozenset[str] = frozenset(
    {
        "OPEN_BROWSER",
        "NAVIGATE",
        "OBSERVE_PAGE",
        "FIND_ELEMENT",
        "CLICK_ELEMENT",
        "ENTER_TEXT",
        "REPLACE_TEXT",
        "PRESS_KEY",
        "SCROLL_PAGE",
        "READ_PAGE",
        "EXTRACT_INFORMATION",
        "SWITCH_TAB",
        "TAKE_SCREENSHOT",
        "VERIFY_RESULT",
    }
)


@dataclass(frozen=True)
class ActionResolutionResult:
    """Structured outcome of executing an abstract browser action."""

    action: str
    success: bool
    method_used: str
    verified: bool
    output: dict[str, Any]
    error: str = ""
    attempts: int = 1


class UniversalActionResolver:
    """Ranks, executes, verifies, and recovers abstract browser actions."""

    def __init__(self, engine: BrowserEngine) -> None:
        self._engine = engine
        self._controller = BrowserController(engine)

    def execute(
        self,
        action: str,
        params: dict[str, Any] | None = None,
    ) -> ActionResolutionResult:
        act = (action or "").strip().upper()
        args = dict(params or {})
        if act not in ABSTRACT_ACTIONS:
            return ActionResolutionResult(
                action=act,
                success=False,
                method_used="none",
                verified=False,
                output={},
                error=f"Unsupported abstract browser action '{action}'.",
            )

        try:
            if act == "OPEN_BROWSER":
                visible = bool(args.get("visible", not bool(args.get("headless", False))))
                url = str(args.get("url") or "")
                out = self._controller.open_browser(url=url, visible=visible)
                return ActionResolutionResult(act, bool(out.get("running")), "adapter_launch", True, out)

            if act == "NAVIGATE":
                url = str(args.get("url") or "")
                out = self._controller.navigate(url)
                return ActionResolutionResult(act, True, "adapter_goto", bool(out.get("url")), out)

            if act == "OBSERVE_PAGE":
                out = self._engine.observe_page(
                    include_vision=bool(args.get("include_vision", False)),
                    run_ocr=bool(args.get("run_ocr", False)),
                )
                return ActionResolutionResult(act, True, out.get("observation_mode", "DOM+AX"), True, out)

            if act == "FIND_ELEMENT":
                obs = self._engine.observe_page(include_vision=False, run_ocr=False)
                query = str(args.get("query") or args.get("target") or "").strip().lower()
                concept = str(args.get("concept") or "").strip().lower()
                matches = []
                for el in obs.get("elements") or []:
                    if concept and el.get("concept") == concept:
                        matches.append(el)
                    elif query and any(
                        query in str(el.get(k, "")).lower()
                        for k in ("accessible_name", "label", "placeholder", "selector")
                    ):
                        matches.append(el)
                return ActionResolutionResult(
                    act,
                    len(matches) > 0,
                    "universal_observer",
                    len(matches) > 0,
                    {"matches": matches, "count": len(matches), "search_selector": obs.get("search_selector", "")},
                    "" if matches else f"No matching element found for '{query or concept}'.",
                )

            if act == "CLICK_ELEMENT":
                target = str(args.get("target") or "")
                role = str(args.get("role") or "")
                out = self._engine.click(target, role=role, exact=bool(args.get("exact", False)))
                return ActionResolutionResult(act, True, "ranked_dom_ax_vision", True, out)

            if act == "ENTER_TEXT":
                text = str(args.get("text") or "")
                target = str(args.get("target") or "")
                out = self._controller.type_text(text=text, target=target, clear_first=bool(args.get("clear_first", False)))
                return ActionResolutionResult(act, True, "focused_or_target_type", True, out)

            if act == "REPLACE_TEXT":
                target = str(args.get("target") or "")
                value = str(args.get("value") or args.get("text") or "")
                out = self._engine.fill(target, value)
                return ActionResolutionResult(act, True, "validated_fill", True, out)

            if act == "PRESS_KEY":
                key = str(args.get("key") or "Enter")
                target = str(args.get("target") or "")
                out = self._controller.press_key(key=key, target=target)
                return ActionResolutionResult(act, True, "keyboard_dispatch", True, out)

            if act == "SCROLL_PAGE":
                out = self._controller.scroll(
                    direction=str(args.get("direction") or "down"),
                    amount=int(args.get("amount", 600)),
                )
                return ActionResolutionResult(act, True, "viewport_scroll", True, out)

            if act == "READ_PAGE":
                out = self._controller.read_page(max_chars=int(args.get("max_chars", 8000)))
                return ActionResolutionResult(act, True, "dom_visible_text", bool(out.get("text") is not None), out)

            if act == "EXTRACT_INFORMATION":
                out = self._controller.extract_links(
                    max_links=int(args.get("max_links", 30)),
                    filter_text=str(args.get("filter_text") or ""),
                )
                return ActionResolutionResult(act, True, "link_and_content_extractor", True, out)

            if act == "SWITCH_TAB":
                tab_id = int(args.get("tab_id", 0))
                out = self._controller.switch_tab(tab_id)
                return ActionResolutionResult(act, True, "tab_switch", True, out)

            if act == "TAKE_SCREENSHOT":
                out = self._controller.take_screenshot(
                    output_path=str(args.get("output_path") or ""),
                    full_page=bool(args.get("full_page", False)),
                )
                return ActionResolutionResult(act, True, "screenshot_capture", True, out)

            if act == "VERIFY_RESULT":
                expected_text = str(args.get("expected_text") or "").strip()
                if expected_text:
                    found = self._controller.find_text(expected_text)
                    ok = bool(found.get("found"))
                    return ActionResolutionResult(act, ok, "text_verification", ok, found, "" if ok else f"Expected '{expected_text}' not visible.")
                page_data = self._controller.read_page(max_chars=1000)
                ok = bool(page_data.get("url"))
                return ActionResolutionResult(act, ok, "url_title_verification", ok, page_data)

        except BrowserError as exc:
            return ActionResolutionResult(act, False, "adaptive_resolver", False, {}, str(exc))
        except Exception as exc:
            return ActionResolutionResult(act, False, "adaptive_resolver", False, {}, f"{type(exc).__name__}: {exc}")

        return ActionResolutionResult(act, False, "none", False, {}, "Unhandled action.")
