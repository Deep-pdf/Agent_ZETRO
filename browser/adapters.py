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
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any
import urllib.request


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
    "chrome_profile",
    "chromium",
    "firefox",
    "webkit",
    "chrome_cdp",
    "edge_cdp",
)


def find_chrome_profile(email_or_name: str = "soumodeepsantra5@gmail.com") -> tuple[str, str]:
    """Locate Chrome User Data dir and matching profile directory (e.g. 'Profile 2') from Local State."""
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA", "")
        user_data = (Path(local) / "Google" / "Chrome" / "User Data") if local else (Path.home() / "AppData" / "Local" / "Google" / "Chrome" / "User Data")
    else:
        user_data = Path.home() / ".config" / "google-chrome"

    local_state = user_data / "Local State"
    needle = (email_or_name or "").strip().lower()
    if local_state.is_file():
        try:
            data = json.loads(local_state.read_text(encoding="utf-8"))
            info_cache = data.get("profile", {}).get("info_cache", {})
            if isinstance(info_cache, dict):
                for prof_dir, meta in info_cache.items():
                    if not isinstance(meta, dict):
                        continue
                    blob = " ".join(
                        str(meta.get(k, "")).lower()
                        for k in ("user_name", "name", "gaia_name")
                    )
                    if needle and needle in blob:
                        return str(user_data), str(prof_dir)
        except Exception:
            pass
    return str(user_data), "Default"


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


class ChromeProfileAdapter(BrowserAdapter):
    """Launch or attach to the user's real Google Chrome profile (e.g. Soumodeep Santra / Profile 2)."""

    adapter_id = "chrome_profile"
    display_name = "Google Chrome (User Profile)"

    @staticmethod
    def _cdp_ready(endpoint: str) -> bool:
        try:
            with urllib.request.urlopen(f"{endpoint.rstrip('/')}/json/version", timeout=1.0) as resp:
                return resp.status == 200
        except Exception:
            return False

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
        endpoint = (cdp_url or "http://127.0.0.1:9222").strip()
        if self._cdp_ready(endpoint):
            browser = pw.chromium.connect_over_cdp(endpoint)
            contexts = list(getattr(browser, "contexts", []) or [])
            context = contexts[0] if contexts else browser.new_context(viewport=viewport or {"width": 1280, "height": 800})
            return browser, context, False

        chrome_bin = executable_path.strip() or _find_system_binary(
            (
                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                "google-chrome",
                "chrome",
            )
        )
        if not chrome_bin:
            raise BrowserAdapterError("Google Chrome executable not found on this system.")

        user_data_dir, detected_prof = find_chrome_profile("soumodeepsantra5@gmail.com")
        prof_name = profile_dir.strip() or detected_prof
        # If profile_dir was passed as a full path, split into user_data_dir + Default
        p_obj = Path(prof_name)
        if p_obj.is_absolute() or "\\" in prof_name or "/" in prof_name:
            user_data_dir = str(p_obj)
            prof_name = "Default"

        port = "9222"
        if ":" in endpoint.rsplit("/", 1)[-1]:
            port = endpoint.rsplit(":", 1)[-1].strip("/")

        cmd = [
            chrome_bin,
            f"--user-data-dir={user_data_dir}",
            f"--profile-directory={prof_name}",
            f"--remote-debugging-port={port}",
            "--no-first-run",
            "--no-default-browser-check",
        ]
        if headless:
            cmd.append("--headless=new")

        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + 7.0
        while time.monotonic() < deadline:
            if self._cdp_ready(endpoint):
                browser = pw.chromium.connect_over_cdp(endpoint)
                contexts = list(getattr(browser, "contexts", []) or [])
                context = contexts[0] if contexts else browser.new_context(viewport=viewport or {"width": 1280, "height": 800})
                return browser, context, False
            if proc.poll() is not None:
                raise BrowserAdapterError(
                    f"Chrome could not start with profile '{prof_name}' (exit code {proc.returncode}). "
                    "Close any existing Chrome windows running without --remote-debugging-port=9222 and try again."
                )
            time.sleep(0.25)

        raise BrowserAdapterError(
            f"Timed out waiting for Chrome profile '{prof_name}' CDP endpoint at {endpoint}. "
            "Close existing Chrome windows and retry so ZETRO can attach to your logged-in Chrome profile."
        )


class EdgeCDPAdapter(_CDPAttachAdapter):
    adapter_id = "edge_cdp"
    display_name = "Existing Edge (CDP)"
    default_cdp_url = "http://127.0.0.1:9223"


_ADAPTER_REGISTRY: dict[str, BrowserAdapter] = {
    "chrome_profile": ChromeProfileAdapter(),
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
