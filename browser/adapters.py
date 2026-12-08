"""Universal Browser Adapter architecture for ZETRO.

Supports:
1. Playwright-managed Chromium (`chromium`)
2. Playwright-managed Firefox (`firefox`)
3. Playwright-managed WebKit (`webkit`)
4. Existing Chrome sessions via CDP (`chrome_cdp`)
5. Existing Edge sessions via CDP (`edge_cdp`)

Never silently switches to another browser when a specific adapter is requested.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any


class BrowserAdapterError(RuntimeError):
    """Raised when a requested browser adapter is unavailable or fails."""


@dataclass(frozen=True)
class BrowserAdapterInfo:
    """Capability and installation metadata for one browser adapter."""

    adapter_id: str
    display_name: str
    installed: bool
    version: str = ""
    executable_path: str = ""
    supports_cdp: bool = False
    supports_persistent_profile: bool = True
    notes: str = ""


SUPPORTED_ADAPTER_IDS: tuple[str, ...] = (
    "chromium",
    "firefox",
    "webkit",
    "chrome_cdp",
    "edge_cdp",
)


def _find_system_binary(candidates: tuple[str, ...]) -> str:
    for raw in candidates:
        p = Path(raw)
        if p.is_file():
            return str(p)
        found = shutil.which(raw)
        if found:
            return found
    return ""


def _playwright_browser_root() -> Path:
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        return (Path(local) / "ms-playwright") if local else (Path.home() / "AppData" / "Local" / "ms-playwright")
    return Path.home() / ".cache" / "ms-playwright"


def _detect_playwright_install(prefix: str) -> tuple[bool, str]:
    root = _playwright_browser_root()
    if not root.is_dir():
        return False, ""
    matches = sorted([p.name for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)])
    if not matches:
        return False, ""
    return True, matches[-1]


class BrowserAdapter(ABC):
    """Abstract base adapter for launching or attaching to a browser engine."""

    adapter_id: str = ""
    display_name: str = ""

    @abstractmethod
    def launch(
        self,
        pw: Any,
        *,
        headless: bool,
        executable_path: str = "",
        profile_dir: str = "",
        cdp_url: str = "",
        viewport: dict[str, int] | None = None,
    ) -> tuple[Any, Any, bool]:
        """Return (browser_or_none, context, owns_browser)."""


class _PlaywrightManagedAdapter(BrowserAdapter):
    """Shared launcher for Playwright-managed Chromium, Firefox, and WebKit."""

    engine_attr: str = "chromium"
    install_cmd: str = "playwright install chromium"

    def launch(
        self,
        pw: Any,
        *,
        headless: bool,
        executable_path: str = "",
        profile_dir: str = "",
        cdp_url: str = "",
        viewport: dict[str, int] | None = None,
    ) -> tuple[Any, Any, bool]:
        launcher = getattr(pw, self.engine_attr, None)
        if launcher is None:
            raise BrowserAdapterError(f"Playwright does not expose '{self.engine_attr}'.")

        vp = viewport or {"width": 1280, "height": 800}
        launch_kwargs: dict[str, Any] = {"headless": bool(headless)}
        if executable_path.strip():
            launch_kwargs["executable_path"] = executable_path.strip()

        try:
            if profile_dir.strip():
                prof = Path(profile_dir).resolve()
                prof.mkdir(parents=True, exist_ok=True)
                context = launcher.launch_persistent_context(
                    user_data_dir=str(prof),
                    accept_downloads=False,
                    viewport=vp,
                    **launch_kwargs,
                )
                return context.browser, context, True

            browser = launcher.launch(**launch_kwargs)
            context = browser.new_context(
                accept_downloads=False,
                viewport=vp,
            )
            return browser, context, True
        except Exception as exc:
            msg = str(exc)
            if "Executable doesn't exist" in msg or "playwright install" in msg.lower():
                raise BrowserAdapterError(
                    f"{self.display_name} is not installed. Run: {self.install_cmd}"
                ) from exc
            raise BrowserAdapterError(
                f"Failed to launch {self.display_name} ({type(exc).__name__}): {msg}"
            ) from exc


class PlaywrightChromiumAdapter(_PlaywrightManagedAdapter):
    adapter_id = "chromium"
    display_name = "Playwright Chromium"
    engine_attr = "chromium"
    install_cmd = "playwright install chromium"


class PlaywrightFirefoxAdapter(_PlaywrightManagedAdapter):
    adapter_id = "firefox"
    display_name = "Playwright Firefox"
    engine_attr = "firefox"
    install_cmd = "playwright install firefox"


class PlaywrightWebKitAdapter(_PlaywrightManagedAdapter):
    adapter_id = "webkit"
    display_name = "Playwright WebKit"
    engine_attr = "webkit"
    install_cmd = "playwright install webkit"


class _CDPAttachAdapter(BrowserAdapter):
    """Attach to an existing Chrome or Edge session over Chrome DevTools Protocol."""

    default_cdp_url: str = "http://127.0.0.1:9222"

    def launch(
        self,
        pw: Any,
        *,
        headless: bool,
        executable_path: str = "",
        profile_dir: str = "",
        cdp_url: str = "",
        viewport: dict[str, int] | None = None,
    ) -> tuple[Any, Any, bool]:
        endpoint = (cdp_url or self.default_cdp_url).strip()
        try:
            browser = pw.chromium.connect_over_cdp(endpoint)
            contexts = list(getattr(browser, "contexts", []) or [])
            if contexts:
                context = contexts[0]
            else:
                context = browser.new_context(
                    accept_downloads=False,
                    viewport=viewport or {"width": 1280, "height": 800},
                )
            return browser, context, False
        except Exception as exc:
            raise BrowserAdapterError(
                f"Could not attach {self.display_name} at '{endpoint}'. "
                f"Launch the browser with --remote-debugging-port=9222 first. ({type(exc).__name__}: {exc})"
            ) from exc


class ChromeCDPAdapter(_CDPAttachAdapter):
    adapter_id = "chrome_cdp"
    display_name = "Existing Chrome (CDP)"


class EdgeCDPAdapter(_CDPAttachAdapter):
    adapter_id = "edge_cdp"
    display_name = "Existing Edge (CDP)"
    default_cdp_url = "http://127.0.0.1:9223"


_ADAPTER_REGISTRY: dict[str, BrowserAdapter] = {
    "chromium": PlaywrightChromiumAdapter(),
    "firefox": PlaywrightFirefoxAdapter(),
    "webkit": PlaywrightWebKitAdapter(),
    "chrome_cdp": ChromeCDPAdapter(),
    "edge_cdp": EdgeCDPAdapter(),
}


def get_browser_adapter(adapter_id: str) -> BrowserAdapter:
    key = (adapter_id or "chromium").strip().lower()
    adapter = _ADAPTER_REGISTRY.get(key)
    if adapter is None:
        raise BrowserAdapterError(
            f"Unsupported browser adapter '{adapter_id}'. Supported: {', '.join(SUPPORTED_ADAPTER_IDS)}."
        )
    return adapter


def detect_available_adapters() -> list[BrowserAdapterInfo]:
    """Inspect installed Playwright engines and system Chrome/Edge binaries."""
    cr_ok, cr_ver = _detect_playwright_install("chromium-")
    ff_ok, ff_ver = _detect_playwright_install("firefox-")
    wk_ok, wk_ver = _detect_playwright_install("webkit-")

    chrome_bin = _find_system_binary(
        (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "google-chrome",
            "chrome",
        )
    )
    edge_bin = _find_system_binary(
        (
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "msedge",
            "microsoft-edge",
        )
    )

    return [
        BrowserAdapterInfo(
            adapter_id="chromium",
            display_name="Playwright Chromium",
            installed=cr_ok,
            version=cr_ver,
            supports_cdp=True,
            supports_persistent_profile=True,
            notes="Managed Chromium engine" if cr_ok else "Run: playwright install chromium",
        ),
        BrowserAdapterInfo(
            adapter_id="firefox",
            display_name="Playwright Firefox",
            installed=ff_ok,
            version=ff_ver,
            supports_cdp=False,
            supports_persistent_profile=True,
            notes="Managed Firefox engine" if ff_ok else "Run: playwright install firefox",
        ),
        BrowserAdapterInfo(
            adapter_id="webkit",
            display_name="Playwright WebKit",
            installed=wk_ok,
            version=wk_ver,
            supports_cdp=False,
            supports_persistent_profile=True,
            notes="Managed WebKit engine" if wk_ok else "Run: playwright install webkit",
        ),
        BrowserAdapterInfo(
            adapter_id="chrome_cdp",
            display_name="Existing Chrome (CDP)",
            installed=bool(chrome_bin),
            executable_path=chrome_bin,
            supports_cdp=True,
            supports_persistent_profile=False,
            notes="Attach via --remote-debugging-port=9222" if chrome_bin else "Chrome binary not found",
        ),
        BrowserAdapterInfo(
            adapter_id="edge_cdp",
            display_name="Existing Edge (CDP)",
            installed=bool(edge_bin),
            executable_path=edge_bin,
            supports_cdp=True,
            supports_persistent_profile=False,
            notes="Attach via --remote-debugging-port=9223" if edge_bin else "Edge binary not found",
        ),
    ]
