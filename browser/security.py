"""Security, URL validation, secret redaction, and sensitive-action gates for ZETRO Browser."""

from __future__ import annotations

from pathlib import Path
import re
from urllib.parse import unquote, urlparse

from security.credential_manager import redact_secrets


class BrowserSecurityError(PermissionError):
    """Raised when a browser URL or action violates ZETRO security policies."""


_ALLOWED_SCHEMES: frozenset[str] = frozenset({"http", "https", "file"})
_BLOCKED_SCHEMES: frozenset[str] = frozenset({"javascript", "data", "vbscript", "chrome", "about"})

_SENSITIVE_ACTION_KEYWORDS: tuple[str, ...] = (
    "submit",
    "send",
    "post",
    "publish",
    "tweet",
    "purchase",
    "buy",
    "checkout",
    "pay",
    "payment",
    "order",
    "transfer",
    "confirm purchase",
    "delete account",
    "sign in",
    "log in",
    "login",
    "upload",
)

_DESTRUCTIVE_GUESS_KEYWORDS: tuple[str, ...] = (
    "delete account",
    "close account",
    "permanently delete",
    "confirm payment",
    "place order",
    "wire transfer",
)

_SENSITIVE_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(cookie\s*[:=]\s*)([^\s;]+)", re.IGNORECASE),
    re.compile(r"(session[_-]?id\s*[:=]\s*)([^\s;&]+)", re.IGNORECASE),
    re.compile(r"(access[_-]?token\s*[:=]\s*)([^\s;&]+)", re.IGNORECASE),
    re.compile(r"(password\s*[:=]\s*)([^\s;&]+)", re.IGNORECASE),
)

_PROTECTED_FILE_PREFIXES: tuple[str, ...] = (
    "c:/windows",
    "c:/program files",
    "c:/program files (x86)",
    "c:/programdata",
)
_BLOCKED_FILENAMES: frozenset[str] = frozenset({".env", "id_rsa", "id_ed25519"})
_BLOCKED_EXTENSIONS: frozenset[str] = frozenset({".pem", ".key", ".pfx", ".p12"})


def redact_browser_secrets(text: str) -> str:
    """Redact API keys, Bearer tokens, cookies, session tokens, and passwords from page text/logs."""
    cleaned = redact_secrets(text or "")
    for pat in _SENSITIVE_TOKEN_PATTERNS:
        cleaned = pat.sub(r"\1***REDACTED***", cleaned)
    return cleaned


def validate_browser_url(raw_url: str) -> str:
    """Validate and normalize a browser navigation URL against allowed schemes and local secrets."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        raise BrowserSecurityError("URL cannot be empty.")

    if "://" not in cleaned and not cleaned.startswith(("about:", "javascript:", "data:", "vbscript:")):
        # Allow bare domain like "example.com" -> https://example.com
        if re.match(r"^[A-Za-z0-9.\-]+(?::\d+)?(?:/.*)?$", cleaned):
            cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme in _BLOCKED_SCHEMES or scheme not in _ALLOWED_SCHEMES:
        raise BrowserSecurityError(
            f"Blocked URL scheme '{scheme or 'none'}'. Only http://, https://, and approved file:// URLs are allowed."
        )

    if scheme == "file":
        raw_path = unquote(parsed.path or "")
        if raw_path.startswith("/") and len(raw_path) >= 3 and raw_path[2] == ":":
            raw_path = raw_path[1:]
        p = Path(raw_path).resolve()
        norm = str(p).replace("\\", "/").lower()
        if any(norm.startswith(pref) for pref in _PROTECTED_FILE_PREFIXES):
            raise BrowserSecurityError(f"Blocked protected system path in file:// URL: {p}")
        if p.name.lower() in _BLOCKED_FILENAMES or p.suffix.lower() in _BLOCKED_EXTENSIONS:
            raise BrowserSecurityError(f"Blocked sensitive secret file in file:// URL: {p.name}")

    return cleaned


def _is_search_context(
    args: dict[str, Any],
    page_context: dict[str, Any] | None = None,
) -> bool:
    if isinstance(page_context, dict) and page_context.get("is_search_box"):
        return True
    target = str(args.get("target") or args.get("selector") or "").lower()
    if any(tok in target for tok in ("search_query", "name='q'", 'name="q"', "searchbox", "search")):
        if not any(kw in target for kw in ("pay", "checkout", "order", "delete", "login", "password", "post", "send")):
            return True
    return False


def is_sensitive_browser_action(
    tool_name: str,
    target_hint: str | dict[str, Any] = "",
    key_name: str = "",
    page_context: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Detect whether a browser interaction involves form submission, messaging, payments, or auth."""
    args_dict = target_hint if isinstance(target_hint, dict) else {}
    if isinstance(target_hint, dict):
        key_name = str(target_hint.get("key") or key_name)
        target_str = str(
            target_hint.get("target")
            or target_hint.get("selector")
            or target_hint.get("url")
            or ""
        )
    else:
        target_str = str(target_hint or "")

    low_target = target_str.lower()
    low_key = (key_name or "").lower()

    if tool_name == "browser_press_key" and low_key in {"enter", "return"}:
        if page_context is not None and _is_search_context(args_dict, page_context):
            return False, ""
        return True, "Pressing Enter may submit a form or send a message."

    if tool_name == "browser_click":
        for kw in _SENSITIVE_ACTION_KEYWORDS:
            if kw in low_target:
                return True, f"Clicking '{target_str}' may perform a sensitive action ('{kw}')."

    if tool_name in {"browser_type", "browser_fill"}:
        if any(tok in low_target for tok in ("password", "passcode", "pin", "card", "cvv", "ssn", "message", "comment", "post")):
            return True, f"Entering data into '{target_str}' involves sensitive or outbound input."

    return False, ""


_INTERACTIVE_BROWSER_TOOLS: frozenset[str] = frozenset(
    {
        "browser_open",
        "browser_navigate",
        "browser_new_tab",
        "browser_close_tab",
        "browser_switch_tab",
        "browser_click",
        "browser_click_at",
        "browser_type",
        "browser_fill",
        "browser_press_key",
        "browser_scroll",
        "browser_refresh",
        "browser_go_back",
        "browser_go_forward",
    }
)


def evaluate_browser_permission(
    tool_name: str,
    args: dict[str, Any],
    permission_mode: str,
    page_context: dict[str, Any] | None = None,
) -> tuple[bool, str, str]:
    """Context-aware risk policy for browser actions across all PermissionModes.

    Returns (needs_approval, risk_level, reason).
    """
    sensitive, sens_reason = is_sensitive_browser_action(
        tool_name,
        args,
        page_context=page_context,
    )
    if sensitive:
        return True, "HIGH", sens_reason

    norm_mode = (permission_mode or "").strip().upper()
    if norm_mode == "ASK EVERY TIME" and tool_name in _INTERACTIVE_BROWSER_TOOLS:
        return (
            True,
            "MEDIUM",
            f"ASK EVERY TIME mode requires approval before executing '{tool_name}'.",
        )

    return False, "LOW", ""


def is_destructive_guess_target(target_hint: str) -> bool:
    """Return True if a click target looks like a destructive/financial button."""
    low = (target_hint or "").lower()
    return any(kw in low for kw in _DESTRUCTIVE_GUESS_KEYWORDS)
