"""Visible ZETRO browser-side agent pointer overlay (isolated CSS namespace).

This module renders an animated Pip-Boy-themed pointer and target highlight
inside the dedicated Chromium page. It NEVER moves the user's native Windows
mouse cursor and gracefully falls back to GUI pointer telemetry if a page
enforces strict Content Security Policy (CSP).
"""

from __future__ import annotations

import json
from typing import Any

SPEED_DURATION_MS: dict[str, int] = {
    "slow": 420,
    "normal": 220,
    "fast": 90,
}

# Self-contained browser overlay script injected via add_init_script / evaluate.
# Uses a unique #zetro-agent-pointer-root namespace with pointer-events: none.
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
        border: 2px solid #33ff66 !important;
        background: rgba(51, 255, 102, 0.10) !important;
        box-shadow: 0 0 12px rgba(51, 255, 102, 0.45) !important;
        border-radius: 4px !important;
        opacity: 0 !important;
        transition: all 140ms ease-out !important;
      }
      #${ROOT_ID} .zetro-ptr-cursor {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        width: 28px !important;
        height: 28px !important;
        margin-left: -4px !important;
        margin-top: -4px !important;
        pointer-events: none !important;
        transition: transform 220ms cubic-bezier(0.22, 1, 0.36, 1) !important;
        filter: drop-shadow(0 0 6px rgba(51, 255, 102, 0.85)) !important;
      }
      #${ROOT_ID} .zetro-ptr-ring {
        position: fixed !important;
        left: 0 !important;
        top: 0 !important;
        width: 34px !important;
        height: 34px !important;
        margin-left: -17px !important;
        margin-top: -17px !important;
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
        background: rgba(8, 22, 12, 0.92) !important;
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
        0% { transform: scale(0.4); opacity: 0.95; }
        100% { transform: scale(1.7); opacity: 0; }
      }
      @keyframes zetroWaitSpin {
        0% { transform: scale(0.85); opacity: 0.8; }
        50% { transform: scale(1.15); opacity: 0.35; }
        100% { transform: scale(0.85); opacity: 0.8; }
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
      <div class="zetro-ptr-ring"></div>
      <svg class="zetro-ptr-cursor" viewBox="0 0 28 28" xmlns="http://www.w3.org/2000/svg">
        <polygon points="3,2 22,12 13,15 10,24" fill="#33ff66" stroke="#06220e" stroke-width="2"/>
      </svg>
      <div class="zetro-ptr-badge">ZETRO</div>
    `;
    host.appendChild(root);
    return root;
  }

  window.__zetroUpdatePointer = function(payload) {
    const root = ensureRoot();
    if (!root) return false;
    const cursor = root.querySelector('.zetro-ptr-cursor');
    const ring = root.querySelector('.zetro-ptr-ring');
    const badge = root.querySelector('.zetro-ptr-badge');
    const hl = root.querySelector('.zetro-ptr-highlight');

    const x = Number(payload.x || 0);
    const y = Number(payload.y || 0);
    const dur = Number(payload.durationMs || 220);
    const state = String(payload.state || 'idle');
    const label = String(payload.label || 'ZETRO');

    cursor.style.transition = `transform ${dur}ms cubic-bezier(0.22, 1, 0.36, 1)`;
    badge.style.transition = `transform ${dur}ms cubic-bezier(0.22, 1, 0.36, 1)`;
    cursor.style.transform = `translate3d(${x}px, ${y}px, 0)`;
    badge.style.transform = `translate3d(${x + 20}px, ${y + 18}px, 0)`;
    badge.textContent = label;

    const colors = {
      idle: '#33ff66',
      moving: '#33ff66',
      clicking: '#88ffaa',
      typing: '#ffd166',
      waiting: '#66d9ff',
      error: '#ff5555'
    };
    const accent = colors[state] || '#33ff66';
    badge.style.borderColor = accent;
    badge.style.color = accent;

    if (state === 'clicking') {
      ring.style.left = `${x}px`;
      ring.style.top = `${y}px`;
      ring.style.borderColor = accent;
      ring.style.animation = 'none';
      void ring.offsetWidth;
      ring.style.animation = 'zetroClickPulse 380ms ease-out 1';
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
) -> bool:
    """Inject (if needed) and update the ZETRO pointer overlay on `page`.

    Returns True if browser-side overlay updated, or False if blocked (e.g. strict CSP)
    so callers can rely on the GUI fallback telemetry.
    """
    duration_ms = SPEED_DURATION_MS.get((speed or "normal").lower(), 220)
    payload = {
        "x": round(float(x), 1),
        "y": round(float(y), 1),
        "state": state,
        "label": label[:32],
        "durationMs": duration_ms,
        "box": box,
    }
    try:
        installed = page.evaluate("() => Boolean(window.__zetroUpdatePointer)")
        if not installed:
            page.evaluate(_OVERLAY_BOOTSTRAP_JS)
        ok = page.evaluate(f"(p) => window.__zetroUpdatePointer(p)", payload)
        return bool(ok)
    except Exception:
        return False


def remove_pointer_overlay(page: Any) -> bool:
    """Cleanly remove the ZETRO pointer overlay from `page`."""
    try:
        return bool(page.evaluate("() => window.__zetroRemovePointer ? window.__zetroRemovePointer() : true"))
    except Exception:
        return False
