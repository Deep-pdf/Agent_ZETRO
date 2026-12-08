"""High-quality Browser Screenshot Engine with metadata, scaling, and freshness checks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import time
from typing import Any
import uuid

from PIL import Image

from browser.security import redact_browser_secrets


@dataclass(frozen=True)
class ScreenshotArtifact:
    """Authoritative viewport screenshot with binding metadata to prevent stale decisions."""

    screenshot_id: str
    session_id: str
    tab_id: int
    url: str
    title: str
    viewport_width: int
    viewport_height: int
    device_pixel_ratio: float
    image_width: int
    image_height: int
    capture_timestamp: str
    captured_monotonic: float
    capture_duration_ms: int
    action_step: str
    file_path: str
    byte_size: int

    def read_bytes(self) -> bytes:
        p = Path(self.file_path)
        if not p.is_file():
            return b""
        return p.read_bytes()

    def to_dict(self) -> dict[str, Any]:
        return {
            "screenshot_id": self.screenshot_id,
            "session_id": self.session_id,
            "tab_id": self.tab_id,
            "url": self.url,
            "title": self.title,
            "viewport_width": self.viewport_width,
            "viewport_height": self.viewport_height,
            "device_pixel_ratio": self.device_pixel_ratio,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "capture_timestamp": self.capture_timestamp,
            "capture_duration_ms": self.capture_duration_ms,
            "action_step": self.action_step,
            "file_path": self.file_path,
            "byte_size": self.byte_size,
        }


class ScreenshotEngine:
    """Captures PNG viewport screenshots with scaling, DPR awareness, and staleness guards."""

    def __init__(
        self,
        *,
        max_width: int = 1280,
        max_height: int = 800,
        max_age_s: float = 20.0,
    ) -> None:
        self._max_width = max(320, int(max_width))
        self._max_height = max(240, int(max_height))
        self._max_age_s = max(2.0, float(max_age_s))
        self._latest: ScreenshotArtifact | None = None
        self._history: list[ScreenshotArtifact] = []

    @property
    def latest(self) -> ScreenshotArtifact | None:
        return self._latest

    def configure(self, *, max_width: int | None = None, max_height: int | None = None) -> None:
        if max_width is not None:
            self._max_width = max(320, int(max_width))
        if max_height is not None:
            self._max_height = max(240, int(max_height))

    def capture_sync(
        self,
        page: Any,
        *,
        session_id: str = "default",
        tab_id: int = 0,
        action_step: str = "observe",
        output_path: Path | str | None = None,
        full_page: bool = False,
    ) -> ScreenshotArtifact:
        """Capture the current visible browser viewport synchronously on the Playwright worker."""
        t0 = time.monotonic()
        if output_path:
            target = Path(output_path).resolve()
        else:
            shot_dir = Path(tempfile.gettempdir()) / "zetro_screenshots"
            shot_dir.mkdir(parents=True, exist_ok=True)
            target = shot_dir / f"zetro_vp_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}.png"
        target.parent.mkdir(parents=True, exist_ok=True)

        vp_meta = page.evaluate(
            """() => ({
                vw: window.innerWidth || 1280,
                vh: window.innerHeight || 800,
                dpr: window.devicePixelRatio || 1
            })"""
        ) or {}
        vw = int(vp_meta.get("vw", 1280))
        vh = int(vp_meta.get("vh", 800))
        dpr = float(vp_meta.get("dpr", 1.0))

        page.screenshot(path=str(target), type="png", full_page=bool(full_page))

        # Preserve aspect ratio and scale down only if exceeding configured max dimensions
        with Image.open(target) as im:
            iw, ih = im.size
            if not full_page and (iw > self._max_width or ih > self._max_height):
                im.thumbnail((self._max_width, self._max_height), Image.Resampling.LANCZOS)
                im.save(target, format="PNG")
                iw, ih = im.size

        dur_ms = int((time.monotonic() - t0) * 1000)
        artifact = ScreenshotArtifact(
            screenshot_id=uuid.uuid4().hex[:12],
            session_id=session_id,
            tab_id=int(tab_id),
            url=redact_browser_secrets(page.url or ""),
            title=page.title() or "",
            viewport_width=vw,
            viewport_height=vh,
            device_pixel_ratio=dpr,
            image_width=iw,
            image_height=ih,
            capture_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            captured_monotonic=time.monotonic(),
            capture_duration_ms=dur_ms,
            action_step=action_step,
            file_path=str(target),
            byte_size=target.stat().st_size,
        )
        self._latest = artifact
        self._history.append(artifact)
        if len(self._history) > 30:
            self._history.pop(0)
        return artifact

    def is_fresh(
        self,
        screenshot_id: str,
        *,
        current_url: str = "",
        current_tab_id: int | None = None,
    ) -> tuple[bool, str]:
        """Verify that `screenshot_id` matches the latest fresh viewport capture."""
        if self._latest is None:
            return False, "No screenshot has been captured yet."
        if screenshot_id != self._latest.screenshot_id:
            return False, f"Stale screenshot '{screenshot_id}' (latest is '{self._latest.screenshot_id}')."
        age = time.monotonic() - self._latest.captured_monotonic
        if age > self._max_age_s:
            return False, f"Screenshot '{screenshot_id}' expired ({age:.1f}s > {self._max_age_s:.1f}s)."
        if current_url and self._latest.url and current_url.rstrip("/") != self._latest.url.rstrip("/"):
            return False, f"Screenshot URL mismatch ('{self._latest.url}' vs current '{current_url}')."
        if current_tab_id is not None and current_tab_id != self._latest.tab_id:
            return False, f"Screenshot tab mismatch (tab {self._latest.tab_id} vs active tab {current_tab_id})."
        return True, "fresh"
