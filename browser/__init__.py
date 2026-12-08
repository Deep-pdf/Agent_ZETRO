"""Intelligent, permission-gated Playwright browser automation package for ZETRO."""

from browser.controller import BrowserController
from browser.engine import BrowserEngine, BrowserError, BrowserStatusSnapshot, get_shared_browser_engine
from browser.security import (
    BrowserSecurityError,
    is_sensitive_browser_action,
    redact_browser_secrets,
    validate_browser_url,
)

__all__ = [
    "BrowserController",
    "BrowserEngine",
    "BrowserError",
    "BrowserSecurityError",
    "BrowserStatusSnapshot",
    "get_shared_browser_engine",
    "is_sensitive_browser_action",
    "redact_browser_secrets",
    "validate_browser_url",
]
