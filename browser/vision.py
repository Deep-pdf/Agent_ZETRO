"""Universal Vision & Local OCR Engine for ZETRO Browser Intelligence.

Provides:
1. Local Windows.Media.Ocr text + bounding-box extraction (zero external binaries).
2. Pillow + NumPy visual control/region detection (inputs, buttons, dialogs).
3. Viewport-normalized coordinate mapping and visual-fallback target matching.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OCRTextBox:
    """Single recognized text span with viewport-relative bounding box."""

    text: str
    x: float
    y: float
    width: float
    height: float

    @property
    def cx(self) -> float:
        return self.x + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.height / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "width": round(self.width, 1),
            "height": round(self.height, 1),
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
        }


@dataclass(frozen=True)
class VisualRegion:
    """Visually detected rectangular control candidate from screenshot pixels."""

    kind: str  # "button_like" | "input_like" | "dialog_like" | "region"
    x: float
    y: float
    width: float
    height: float
    label: str = ""

    @property
    def cx(self) -> float:
        return self.x + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.height / 2.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "width": round(self.width, 1),
            "height": round(self.height, 1),
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
        }


_WIN_OCR_PS = r"""
$ErrorActionPreference = 'Stop'
$ImgPath = $env:ZETRO_OCR_IMAGE
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($WinRtTask, $ResultType) {
  $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
  $netTask.Wait(-1) | Out-Null
  return $netTask.Result
}
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImgPath)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$lines = @()
foreach ($ln in $res.Lines) {
  $words = @($ln.Words)
  if ($words.Count -eq 0) { continue }
  $minX = [double]::PositiveInfinity; $minY = [double]::PositiveInfinity
  $maxX = 0.0; $maxY = 0.0
  foreach ($w in $words) {
    $r = $w.BoundingRect
    if ($r.X -lt $minX) { $minX = $r.X }
    if ($r.Y -lt $minY) { $minY = $r.Y }
    if (($r.X + $r.Width) -gt $maxX) { $maxX = $r.X + $r.Width }
    if (($r.Y + $r.Height) -gt $maxY) { $maxY = $r.Y + $r.Height }
  }
  $lines += [PSCustomObject]@{
    text = $ln.Text
    x = [Math]::Round($minX, 1)
    y = [Math]::Round($minY, 1)
    width = [Math]::Round(($maxX - $minX), 1)
    height = [Math]::Round(($maxY - $minY), 1)
  }
}
$lines | ConvertTo-Json -Compress
"""


def extract_ocr_regions(image_path: Path | str, timeout_s: float = 12.0) -> list[OCRTextBox]:
    """Run local Windows OCR on `image_path` and return viewport-mapped text boxes."""
    img = Path(image_path).resolve()
    if not img.is_file():
        return []
    try:
        env = dict(os.environ)
        env["ZETRO_OCR_IMAGE"] = str(img)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _WIN_OCR_PS],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        raw = (proc.stdout or "").strip()
        if proc.returncode != 0 or not raw:
            return []
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return []
        out: list[OCRTextBox] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("text", "")).strip()
            if not txt:
                continue
            out.append(
                OCRTextBox(
                    text=txt,
                    x=float(item.get("x", 0.0)),
                    y=float(item.get("y", 0.0)),
                    width=max(1.0, float(item.get("width", 1.0))),
                    height=max(1.0, float(item.get("height", 1.0))),
                )
            )
        return out
    except Exception:
        return []


def detect_visual_regions(image_path: Path | str, max_regions: int = 30) -> list[VisualRegion]:
    """Detect high-contrast rectangular interactive regions from a screenshot using NumPy."""
    img_path = Path(image_path).resolve()
    if not img_path.is_file():
        return []
    try:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            # Downscale 2x for fast edge scanning, then map back to viewport pixels
            scale = 2 if w >= 600 and h >= 400 else 1
            small = rgb.resize((max(1, w // scale), max(1, h // scale)))
            arr = np.asarray(small, dtype=np.int16)
    except Exception:
        return []

    gray = (arr[:, :, 0] * 30 + arr[:, :, 1] * 59 + arr[:, :, 2] * 11) // 100
    dx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    dy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edges = (dx > 18) | (dy > 18)

    sh, sw = edges.shape
    # Coarse grid connected-region scan (8x8 cells) to find compact rectangular controls
    cell = 8
    gh, gw = sh // cell, sw // cell
    if gh < 2 or gw < 2:
        return []
    grid = edges[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).any(axis=(1, 3))

    visited = np.zeros_like(grid, dtype=bool)
    regions: list[VisualRegion] = []
    for r in range(gh):
        for c in range(gw):
            if not grid[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            min_r = max_r = r
            min_c = max_c = c
            cells = 0
            while stack:
                cr, cc = stack.pop()
                cells += 1
                if cr < min_r:
                    min_r = cr
                if cr > max_r:
                    max_r = cr
                if cc < min_c:
                    min_c = cc
                if cc > max_c:
                    max_c = cc
                for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr < gh and 0 <= nc < gw and grid[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            bw = (max_c - min_c + 1) * cell * scale
            bh = (max_r - min_r + 1) * cell * scale
            bx = min_c * cell * scale
            by = min_r * cell * scale
            if bw < 28 or bh < 18 or (bw > w * 0.92 and bh > h * 0.85):
                continue
            aspect = bw / float(max(1, bh))
            if bw > 260 and bh > 180:
                kind = "dialog_like"
            elif aspect >= 3.2 and 22 <= bh <= 72:
                kind = "input_like"
            elif 40 <= bw <= 280 and 20 <= bh <= 64:
                kind = "button_like"
            else:
                kind = "region"
            regions.append(VisualRegion(kind=kind, x=float(bx), y=float(by), width=float(bw), height=float(bh)))
            if len(regions) >= max_regions * 2:
                break
        if len(regions) >= max_regions * 2:
            break

    # Prefer smaller focused controls over huge wrappers
    regions.sort(key=lambda reg: reg.width * reg.height)
    return regions[:max_regions]


def analyze_screenshot(
    image_path: Path | str,
    *,
    run_ocr: bool = True,
) -> dict[str, Any]:
    """Run visual region detection + optional local OCR and associate labels."""
    ocr_boxes = extract_ocr_regions(image_path) if run_ocr else []
    visual_regions = detect_visual_regions(image_path)

    annotated: list[VisualRegion] = []
    for reg in visual_regions:
        matched_labels = [
            o.text
            for o in ocr_boxes
            if (reg.x - 12 <= o.cx <= reg.x + reg.width + 12)
            and (reg.y - 12 <= o.cy <= reg.y + reg.height + 12)
        ]
        annotated.append(
            VisualRegion(
                kind=reg.kind,
                x=reg.x,
                y=reg.y,
                width=reg.width,
                height=reg.height,
                label=" ".join(matched_labels)[:80],
            )
        )

    return {
        "ocr_text_boxes": [o.to_dict() for o in ocr_boxes],
        "ocr_full_text": "\n".join(o.text for o in ocr_boxes),
        "visual_regions": [r.to_dict() for r in annotated],
        "ocr_count": len(ocr_boxes),
        "region_count": len(annotated),
    }


def get_vision_capabilities() -> dict[str, Any]:
    """Report actual availability of local visual region detection and OCR."""
    pil_ok = Image is not None and np is not None
    ocr_ok = False
    ocr_err = ""
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null; "
                "$e = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages(); "
                "if ($null -eq $e) { exit 2 } else { Write-Output $e.RecognizerLanguage.LanguageTag }",
            ],
            capture_output=True,
            text=True,
            timeout=6.0,
            check=False,
        )
        ocr_ok = proc.returncode == 0 and bool((proc.stdout or "").strip())
        if not ocr_ok:
            ocr_err = (proc.stderr or "Windows.Media.Ocr unavailable").strip()
    except Exception as exc:
        ocr_err = str(exc)

    return {
        "vision_available": bool(pil_ok),
        "ocr_available": bool(ocr_ok),
        "ocr_engine": "Windows.Media.Ocr" if ocr_ok else "unavailable",
        "region_detector": "Pillow+NumPy" if pil_ok else "unavailable",
        "error": ocr_err,
    }


def find_visual_target(
    query: str,
    vision_data: dict[str, Any],
) -> dict[str, Any] | None:
    """Locate a visual/OCR target matching `query` when DOM locators fail."""
    needle = (query or "").strip().lower()
    if not needle:
        return None

    # 1. Exact/substring match in OCR text boxes
    for box in vision_data.get("ocr_text_boxes") or []:
        txt = str(box.get("text", "")).lower()
        if needle in txt or txt in needle:
            return {
                "source": "ocr",
                "text": box.get("text", ""),
                "cx": float(box["cx"]),
                "cy": float(box["cy"]),
                "box": box,
            }

    # 2. Match annotated visual region labels
    for reg in vision_data.get("visual_regions") or []:
        lbl = str(reg.get("label", "")).lower()
        if lbl and (needle in lbl or lbl in needle):
            return {
                "source": "visual_region",
                "text": reg.get("label", ""),
                "cx": float(reg["cx"]),
                "cy": float(reg["cy"]),
                "box": reg,
            }

    return None
