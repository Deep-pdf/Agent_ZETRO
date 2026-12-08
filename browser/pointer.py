"""Visible ZETRO browser-side agent pointer overlay (isolated CSS namespace).

Renders an animated Pip-Boy pointer INSIDE the dedicated browser window,
following real Playwright mouse movements with pointer trail, hover glow,
click ripple, typing badge, and waiting spinner. Never moves the OS cursor.
"""

from __future__ import annotations

from typing import Any

SPEED_DURATION_MS: dict[str, int] = {
    "slow": 420,
    "normal": 220,
    "fast": 90,
}

_OVERLAY_BOOTSTRAP_JS = r"""
(() => {
  if (window.__zetroPointerInstalled) return true;
  window.__zetroPointerInstalled = true;

  const ROOT_ID = 'zetro-agent-pointer-root';
  const STYLE_ID = 'zetro-agent-pointer-style';

  function ensureStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement('style');
    style.id = STYLE_ID;
    style.textContent = `
      #${ROOT_ID} {
        all: initial;
        position: fixed !important;
        inset: 0 !important;
        pointer-events: none !important;
        z-index: 2147483647 !important;
        overflow: hidden !important;
      }
      #${ROOT_ID} .zetro-ptr-highlight {
        position: fixed !important;
        pointer-events: none !important;
        border: 2px solid #00f5d4 !important;
        background: rgba(0, 245, 212, 0.12) !important;
        box-shadow: 0 0 12px rgba(0, 245, 212, 0.45) !important;
        border-radius: 4px !important;
        opacity: 0 !important;
        transition: all 140ms ease-out !important;
      }
      #${ROOT_ID} .zetro-ptr-trail-dot {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        width: 8px !important;
        height: 8px !important;
        margin-left: -4px !important;
        margin-top: -4px !important;
        border-radius: 50% !important;
        background: #00f5d4 !important;
        box-shadow: 0 0 6px #33ff66 !important;
        pointer-events: none !important;
        opacity: 0 !important;
        transition: opacity 380ms ease-out !important;
      }
      #${ROOT_ID} .zetro-ptr-cursor {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        width: 36px !important;
        height: 36px !important;
        margin-left: -6px !important;
        margin-top: -6px !important;
        pointer-events: none !important;
        transition: transform 240ms cubic-bezier(0.22, 1, 0.36, 1) !important;
        filter: drop-shadow(0 0 10px rgba(0, 245, 212, 0.95)) !important;
      }
      #${ROOT_ID} .zetro-ptr-ring {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        width: 36px !important;
        height: 36px !important;
        margin-left: -18px !important;
        margin-top: -18px !important;
        border-radius: 50% !important;
        border: 2px solid #33ff66 !important;
        opacity: 0 !important;
        pointer-events: none !important;
      }
      #${ROOT_ID} .zetro-ptr-badge {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        padding: 2px 7px !important;
        border-radius: 3px !important;
        background: rgba(6, 18, 12, 0.92) !important;
        border: 1px solid #33ff66 !important;
        color: #33ff66 !important;
        font-family: Consolas, monospace !important;
        font-size: 11px !important;
        font-weight: 700 !important;
        letter-spacing: 0.6px !important;
        white-space: nowrap !important;
        pointer-events: none !important;
        transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1) !important;
      }
      @keyframes zetroClickPulse {
        0% { transform: scale(0.4); opacity: 0.98; }
        100% { transform: scale(1.85); opacity: 0; }
      }
      @keyframes zetroHoverGlow {
        0% { transform: scale(0.8); opacity: 0.75; }
        50% { transform: scale(1.1); opacity: 0.45; }
        100% { transform: scale(0.8); opacity: 0.75; }
      }
      @keyframes zetroWaitSpin {
        0% { transform: scale(0.85); opacity: 0.85; }
        50% { transform: scale(1.2); opacity: 0.35; }
        100% { transform: scale(0.85); opacity: 0.85; }
      }
    `;
    (document.head || document.documentElement).appendChild(style);
  }

  function ensureRoot() {
    ensureStyles();
    let root = document.getElementById(ROOT_ID);
    if (root) return root;
    const host = document.body || document.documentElement;
    if (!host) return null;
    root = document.createElement('div');
    root.id = ROOT_ID;
    root.setAttribute('aria-hidden', 'true');
    root.innerHTML = `
      <div class="zetro-ptr-highlight"></div>
      <div class="zetro-ptr-trail-dot"></div>
      <div class="zetro-ptr-trail-dot"></div>
      <div class="zetro-ptr-trail-dot"></div>
      <div class="zetro-ptr-trail-dot"></div>
      <div class="zetro-ptr-trail-dot"></div>
      <div class="zetro-ptr-ring"></div>
      <svg class="zetro-ptr-cursor" viewBox="0 0 36 36" xmlns="http://www.w3.org/2000/svg">
        <circle cx="14" cy="14" r="10" fill="none" stroke="#00f5d4" stroke-width="1.6" stroke-dasharray="3 2"/>
        <polygon points="4,3 27,13 16,17 12,29" fill="#00f5d4" stroke="#051b14" stroke-width="2"/>
        <circle cx="14" cy="14" r="2.2" fill="#ffd166"/>
      </svg>
      <div class="zetro-ptr-badge">ZETRO AGENT</div>
    `;
    host.appendChild(root);
    return root;
  }

  let trailIdx = 0;
  let lastX = 640;
  let lastY = 400;

  window.__zetroUpdatePointer = function(payload) {
    const root = ensureRoot();
    if (!root) return false;
    const cursor = root.querySelector('.zetro-ptr-cursor');
    const ring = root.querySelector('.zetro-ptr-ring');
    const badge = root.querySelector('.zetro-ptr-badge');
    const hl = root.querySelector('.zetro-ptr-highlight');
    const dots = root.querySelectorAll('.zetro-ptr-trail-dot');

    const x = Number(payload.x || 0);
    const y = Number(payload.y || 0);
    const dur = Number(payload.durationMs || 220);
    const state = String(payload.state || 'idle');
    const label = String(payload.label || 'ZETRO');
    const showClick = payload.showClickEffects !== false;
    const showTrail = payload.showTrail !== false;

    if (showTrail && dots.length > 0 && (Math.abs(x - lastX) > 4 || Math.abs(y - lastY) > 4)) {
      const dot = dots[trailIdx % dots.length];
      trailIdx++;
      dot.style.transform = `translate3d(${lastX}px, ${lastY}px, 0)`;
      dot.style.opacity = '0.75';
      setTimeout(() => { dot.style.opacity = '0'; }, 60);
    } else if (!showTrail) {
      dots.forEach(d => { d.style.opacity = '0'; });
    }
    lastX = x;
    lastY = y;

    cursor.style.transition = `transform ${dur}ms cubic-bezier(0.22, 1, 0.36, 1)`;
    badge.style.transition = `transform ${dur}ms cubic-bezier(0.22, 1, 0.36, 1)`;
    cursor.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    badge.style.transform = `translate3d(${x + 20}px, ${y + 18}px, 0)`;
    badge.textContent = label;

    const colors = {
      idle: '#33ff66',
      moving: '#00f5d4',
      hovering: '#00f5d4',
      clicking: '#88ffaa',
      typing: '#ffd166',
      waiting: '#66d9ff',
      error: '#ff5555'
    };
    const accent = colors[state] || '#33ff66';
    badge.style.borderColor = accent;
    badge.style.color = accent;

    if (state === 'clicking' && showClick) {
      ring.style.left = `${x}px`;
      ring.style.top = `${y}px`;
      ring.style.borderColor = accent;
      ring.style.animation = 'none';
      void ring.offsetWidth;
      ring.style.animation = 'zetroClickPulse 380ms ease-out 1';
    } else if (state === 'hovering') {
      ring.style.left = `${x}px`;
      ring.style.top = `${y}px`;
      ring.style.borderColor = accent;
      ring.style.animation = 'zetroHoverGlow 900ms ease-in-out infinite';
    } else if (state === 'waiting') {
      ring.style.left = `${x}px`;
      ring.style.top = `${y}px`;
      ring.style.borderColor = accent;
      ring.style.animation = 'zetroWaitSpin 900ms ease-in-out infinite';
    } else {
      ring.style.animation = 'none';
      ring.style.opacity = '0';
    }

    if (payload.box && Number(payload.box.width) > 0 && Number(payload.box.height) > 0) {
      hl.style.left = `${payload.box.x}px`;
      hl.style.top = `${payload.box.y}px`;
      hl.style.width = `${payload.box.width}px`;
      hl.style.height = `${payload.box.height}px`;
      hl.style.opacity = '1';
    } else {
      hl.style.opacity = '0';
    }
    return true;
  };

  window.__zetroRemovePointer = function() {
    const root = document.getElementById(ROOT_ID);
    if (root) root.remove();
    const st = document.getElementById(STYLE_ID);
    if (st) st.remove();
    return true;
  };

  ensureRoot();
  return true;
})();
"""


def get_pointer_init_script() -> str:
    """Return the init script registered on BrowserContext so overlays survive navigation."""
    return _OVERLAY_BOOTSTRAP_JS


def update_pointer_overlay(
    page: Any,
    *,
    x: float,
    y: float,
    state: str = "idle",
    label: str = "ZETRO",
    speed: str = "normal",
    box: dict[str, float] | None = None,
    show_click_effects: bool = True,
    show_trail: bool = True,
) -> bool:
    """Inject (if needed) and update the ZETRO pointer overlay on `page`."""
    duration_ms = SPEED_DURATION_MS.get((speed or "normal").lower(), 220)
    payload = {
        "x": round(float(x), 1),
        "y": round(float(y), 1),
        "state": state,
        "label": label[:32],
        "durationMs": duration_ms,
        "box": box,
        "showClickEffects": bool(show_click_effects),
        "showTrail": bool(show_trail),
    }
    try:
        installed = page.evaluate("() => Boolean(window.__zetroUpdatePointer)")
        if not installed:
            page.evaluate(_OVERLAY_BOOTSTRAP_JS)
        ok = page.evaluate("(p) => window.__zetroUpdatePointer(p)", payload)
        return bool(ok)
    except Exception:
        return False


def remove_pointer_overlay(page: Any) -> bool:
    """Cleanly remove the ZETRO pointer overlay from `page`."""
    try:
        return bool(page.evaluate("() => window.__zetroRemovePointer ? window.__zetroRemovePointer() : true"))
    except Exception:
        return False
