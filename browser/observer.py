"""Universal, website-independent Page Observation Engine for ZETRO.

Normalizes DOM, Shadow DOM, nested frames, ARIA roles/labels, visible text,
page-level UI concepts (search boxes, login forms, dialogs, captchas, consent
banners, pagination, etc.), and optional Vision + OCR detections into one
common representation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tempfile
import time
from typing import Any

from browser.security import redact_browser_secrets
from browser.vision import analyze_screenshot


@dataclass(frozen=True)
class NormalizedElement:
    """Website-independent representation of a visible interactive UI element."""

    concept: str  # search_box, button, navigation_link, text_field, dropdown, checkbox, dialog, menu, tab, upload_control, download_link, pagination, ...
    tag: str
    role: str
    accessible_name: str
    label: str
    placeholder: str
    element_type: str
    visible: bool
    enabled: bool
    selector: str
    x: float
    y: float
    width: float
    height: float
    in_shadow_dom: bool = False
    frame_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept": self.concept,
            "tag": self.tag,
            "role": self.role,
            "accessible_name": self.accessible_name,
            "label": self.label,
            "placeholder": self.placeholder,
            "element_type": self.element_type,
            "visible": self.visible,
            "enabled": self.enabled,
            "selector": self.selector,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "width": round(self.width, 1),
            "height": round(self.height, 1),
            "in_shadow_dom": self.in_shadow_dom,
            "frame_url": self.frame_url,
        }


@dataclass
class PageObservation:
    """Normalized universal snapshot of a web page."""

    url: str
    title: str
    ready_state: str
    viewport_width: int
    viewport_height: int
    scroll_y: float
    scroll_height: float
    layout_signature: str
    elements: list[NormalizedElement] = field(default_factory=list)
    concepts_present: tuple[str, ...] = ()
    search_selector: str = ""
    visible_text_excerpt: str = ""
    accessibility_summary: list[dict[str, Any]] = field(default_factory=list)
    vision: dict[str, Any] = field(default_factory=dict)
    screenshot_path: str = ""
    observation_mode: str = "DOM+AX"

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "ready_state": self.ready_state,
            "viewport": {"width": self.viewport_width, "height": self.viewport_height},
            "scroll_y": self.scroll_y,
            "scroll_height": self.scroll_height,
            "layout_signature": self.layout_signature,
            "element_count": len(self.elements),
            "elements": [e.to_dict() for e in self.elements],
            "concepts_present": list(self.concepts_present),
            "search_selector": self.search_selector,
            "visible_text_excerpt": self.visible_text_excerpt,
            "accessibility_count": len(self.accessibility_summary),
            "vision": self.vision,
            "screenshot_path": self.screenshot_path,
            "observation_mode": self.observation_mode,
        }


_COLLECT_DOM_AND_SHADOW_JS = r"""
() => {
  const isVis = (el) => {
    const st = window.getComputedStyle(el);
    if (!st || st.display === 'none' || st.visibility === 'hidden' || st.opacity === '0') return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  };
  const getLabel = (el) => {
    if (el.getAttribute && el.getAttribute('aria-label')) return el.getAttribute('aria-label').trim();
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl) return (lbl.innerText || '').trim();
    }
    const parentLbl = el.closest ? el.closest('label') : null;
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

  const query = 'input, textarea, select, button, a[href], video, audio, [role="searchbox"], [role="textbox"], [role="combobox"], [role="button"], [role="tab"], [role="menuitem"], [role="dialog"], dialog';
  const collected = [];
  const walk = (root, inShadow) => {
    if (!root || collected.length >= 80) return;
    const nodes = root.querySelectorAll ? root.querySelectorAll(query) : [];
    for (const el of nodes) {
      if (collected.length >= 80) break;
      if (isVis(el)) {
        const tag = el.tagName.toLowerCase();
        const typeAttr = (el.getAttribute('type') || '').toLowerCase();
        if (!(tag === 'input' && typeAttr === 'hidden')) {
          const r = el.getBoundingClientRect();
          const label = getLabel(el);
          const ph = (el.getAttribute('placeholder') || '').trim();
          const role = (el.getAttribute('role') || (tag === 'button' ? 'button' : (tag === 'a' ? 'link' : (tag === 'select' ? 'combobox' : (tag === 'dialog' ? 'dialog' : (typeAttr === 'search' ? 'searchbox' : (tag === 'input' || tag === 'textarea' ? 'textbox' : tag))))))).trim();
          const accName = (label || el.innerText || el.getAttribute('title') || ph || '').trim().slice(0, 90);
          collected.push({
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
            id_attr: (el.id || '').trim(),
            href: (el.getAttribute('href') || '').trim(),
            download_attr: el.hasAttribute('download'),
            x: r.left,
            y: r.top,
            width: r.width,
            height: r.height,
            in_shadow_dom: inShadow,
            in_nav: Boolean(el.closest && el.closest('header, nav, footer')),
            is_ad: Boolean(el.closest && el.closest('[data-ad], [aria-label*="Sponsored" i], .ad-showing, ytd-ad-slot-renderer'))
          });
        }
      }
    }
    const all = root.querySelectorAll ? root.querySelectorAll('*') : [];
    for (const host of all) {
      if (host.shadowRoot) walk(host.shadowRoot, true);
    }
  };
  walk(document, false);

  const bodyText = ((document.body && document.body.innerText) || '').trim();
  const hasInfiniteScroll = Boolean(document.documentElement.scrollHeight > window.innerHeight * 2.2);
  return {
    ready_state: document.readyState,
    viewport_width: window.innerWidth || 1280,
    viewport_height: window.innerHeight || 800,
    scroll_y: window.scrollY || 0,
    scroll_height: document.documentElement.scrollHeight || 800,
    has_infinite_scroll: hasInfiniteScroll,
    body_excerpt: bodyText.slice(0, 2500),
    elements: collected
  };
}
"""


def _classify_concept(raw: dict[str, Any]) -> str:
    tag = str(raw.get("tag", "")).lower()
    role = str(raw.get("role", "")).lower()
    el_type = str(raw.get("element_type", "")).lower()
    blob = " ".join(
        str(raw.get(k, "")).lower()
        for k in ("role", "accessible_name", "label", "placeholder", "name_attr", "id_attr", "selector", "href")
    )
    if el_type == "file":
        return "upload_control"
    if el_type == "checkbox":
        return "checkbox"
    if tag == "select":
        return "dropdown"
    if tag == "dialog" or role == "dialog":
        return "dialog"
    if role == "tab":
        return "tab"
    if role in {"menuitem", "menu"}:
        return "menu"
    if el_type == "password" or any(tok in blob for tok in ("password", "sign in", "log in", "login")):
        return "login_form"
    if any(tok in blob for tok in ("captcha", "recaptcha", "turnstile", "verify you are human")):
        return "captcha"
    if any(tok in blob for tok in ("cookie", "consent", "accept all", "gdpr")):
        return "consent_banner"
    if raw.get("download_attr") or any(ext in str(raw.get("href", "")).lower() for ext in (".zip", ".pdf", ".exe", ".csv")):
        return "download_link"
    if any(tok in blob for tok in ("next page", "prev page", "pagination", "page 2")):
        return "pagination"
    if tag in {"input", "textarea"} or role in {"searchbox", "combobox", "textbox"}:
        if el_type in {"submit", "button"}:
            return "button"
        if role in {"searchbox", "combobox"} or el_type == "search" or any(
            tok in blob for tok in ("search", "search_query", "query")
        ):
            return "search_box"
        return "text_field"
    if tag == "button" or role == "button":
        return "button"
    if tag in {"video", "audio"} or any(tok in blob for tok in ("play", "pause", "mute", "fullscreen")):
        if tag in {"video", "audio"}:
            return "media_player"
        return "player_control"
    if tag == "a" or role == "link":
        if any(tok in str(raw.get("href", "")).lower() for tok in ("/watch", "/pin/", "/video", "/reel")) or raw.get("width", 0) >= 160 and raw.get("height", 0) >= 90:
            return "media_result"
        return "navigation_link"
    return "control"


def observe_page_sync(
    page: Any,
    *,
    include_vision: bool = False,
    run_ocr: bool = False,
    screenshot_path: Path | str | None = None,
) -> PageObservation:
    """Build a normalized PageObservation from DOM, Shadow DOM, AX tree, and optional Vision."""
    try:
        page.wait_for_load_state("domcontentloaded", timeout=3000)
    except Exception:
        pass

    raw = page.evaluate(_COLLECT_DOM_AND_SHADOW_JS) or {}
    raw_elements = list(raw.get("elements") or [])

    elements: list[NormalizedElement] = []
    concepts: list[str] = []
    search_candidates: list[tuple[int, str]] = []

    for item in raw_elements:
        concept = _classify_concept(item)
        if concept not in concepts:
            concepts.append(concept)
        norm = NormalizedElement(
            concept=concept,
            tag=str(item.get("tag", "")),
            role=str(item.get("role", "")),
            accessible_name=redact_browser_secrets(str(item.get("accessible_name", ""))),
            label=redact_browser_secrets(str(item.get("label", ""))),
            placeholder=redact_browser_secrets(str(item.get("placeholder", ""))),
            element_type=str(item.get("element_type", "")),
            visible=bool(item.get("visible", True)),
            enabled=bool(item.get("enabled", True)),
            selector=str(item.get("selector", "")),
            x=float(item.get("x", 0.0)),
            y=float(item.get("y", 0.0)),
            width=float(item.get("width", 0.0)),
            height=float(item.get("height", 0.0)),
            in_shadow_dom=bool(item.get("in_shadow_dom", False)),
        )
        elements.append(norm)
        if concept == "search_box" and norm.enabled:
            score = 5 if norm.role in {"searchbox", "combobox"} or norm.element_type == "search" else 3
            search_candidates.append((score, norm.selector))

    if raw.get("has_infinite_scroll") and "infinite_scroll" not in concepts:
        concepts.append("infinite_scroll")

    search_candidates.sort(key=lambda x: x[0], reverse=True)
    best_search = search_candidates[0][1] if search_candidates else ""

    # Accessibility snapshot (best-effort across Chromium/Firefox/WebKit)
    ax_nodes: list[dict[str, Any]] = []
    try:
        ax = page.accessibility.snapshot(interesting_only=True)
        if isinstance(ax, dict):
            stack = [ax]
            while stack and len(ax_nodes) < 40:
                node = stack.pop(0)
                role = node.get("role", "")
                name = node.get("name", "")
                if role and name:
                    ax_nodes.append({"role": role, "name": redact_browser_secrets(str(name))[:80]})
                for ch in (node.get("children") or []):
                    if isinstance(ch, dict):
                        stack.append(ch)
    except Exception:
        pass

    vision_data: dict[str, Any] = {}
    shot_file = ""
    obs_mode = "DOM+AX"
    if include_vision:
        try:
            if screenshot_path:
                target = Path(screenshot_path).resolve()
            else:
                shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
                shot_dir.mkdir(parents=True, exist_ok=True)
                target = shot_dir / f"obs_{int(time.time() * 1000)}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(target))
            shot_file = str(target)
            vision_data = analyze_screenshot(target, run_ocr=run_ocr)
            obs_mode = "DOM+AX+VISION+OCR" if run_ocr else "DOM+AX+VISION"
        except Exception:
            pass

    url_clean = redact_browser_secrets(page.url or "")
    vp_w = int(raw.get("viewport_width", 1280))
    vp_h = int(raw.get("viewport_height", 800))
    scroll_y = float(raw.get("scroll_y", 0.0))
    sig = f"{url_clean}|{vp_w}x{vp_h}|y={int(scroll_y)}|n={len(elements)}"

    return PageObservation(
        url=url_clean,
        title=page.title() or "",
        ready_state=str(raw.get("ready_state", "")),
        viewport_width=vp_w,
        viewport_height=vp_h,
        scroll_y=scroll_y,
        scroll_height=float(raw.get("scroll_height", 800.0)),
        layout_signature=sig,
        elements=elements,
        concepts_present=tuple(concepts),
        search_selector=best_search,
        visible_text_excerpt=redact_browser_secrets(str(raw.get("body_excerpt", ""))),
        accessibility_summary=ax_nodes,
        vision=vision_data,
        screenshot_path=shot_file,
        observation_mode=obs_mode,
    )
