"""Dynamic OS-level filesystem and drive discovery for ZETRO."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import string


class DriveStatus:
    """Canonical drive accessibility statuses."""

    ACCESSIBLE = "Accessible"
    PARTIALLY_ACCESSIBLE = "Partially accessible"
    ACCESS_DENIED = "Access denied"
    DISCONNECTED = "Disconnected"


@dataclass(frozen=True)
class DriveInfo:
    """Represents a dynamically discovered filesystem drive or mount."""

    root: str
    drive_type: str
    status: str
    detail: str = ""


@dataclass(frozen=True)
class FilesystemIndex:
    """Snapshot of dynamically discovered drives and user profile folders."""

    drives: tuple[DriveInfo, ...]
    user_folders: dict[str, Path]
    refreshed_at: str


_DRIVE_TYPE_NAMES: dict[int, str] = {
    0: "unknown",
    1: "no_root_dir",
    2: "removable",
    3: "fixed",
    4: "network",
    5: "cdrom",
    6: "ramdisk",
}

_PROTECTED_TOP_NAMES: frozenset[str] = frozenset(
    {
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
        "system volume information",
        "$recycle.bin",
    }
)


def resolve_user_downloads_dir() -> Path:
    """Resolve the current OS user's Downloads directory dynamically."""
    if os.name == "nt":
        try:
            # FOLDERID_Downloads = {374DE290-123F-4565-9164-39C4925E467B}
            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", ctypes.c_uint32),
                    ("Data2", ctypes.c_uint16),
                    ("Data3", ctypes.c_uint16),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            guid = _GUID(
                0x374DE290,
                0x123F,
                0x4565,
                (ctypes.c_ubyte * 8)(0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B),
            )
            p_path = ctypes.c_wchar_p()
            hr = ctypes.windll.shell32.SHGetKnownFolderPath(
                ctypes.byref(guid), 0, None, ctypes.byref(p_path)
            )
            if hr == 0 and p_path.value:
                resolved = Path(p_path.value).resolve()
                ctypes.windll.ole32.CoTaskMemFree(p_path)
                return resolved
        except Exception:
            pass
    return (Path.home() / "Downloads").resolve()


def discover_user_folders() -> dict[str, Path]:
    """Discover standard folders for the current logged-in OS user."""
    home = Path.home().resolve()
    folders: dict[str, Path] = {"Home": home}
    candidates = ("Desktop", "Documents", "Pictures", "Music", "Videos")
    for name in candidates:
        p = (home / name).resolve()
        if p.exists():
            folders[name] = p
    downloads = resolve_user_downloads_dir()
    folders["Downloads"] = downloads
    return folders


def probe_drive_status(root_path: Path, drive_type: str = "fixed") -> DriveInfo:
    """Inspect a drive root using current OS user permissions without elevating."""
    root_str = str(root_path)
    try:
        if not root_path.exists():
            return DriveInfo(
                root=root_str,
                drive_type=drive_type,
                status=DriveStatus.DISCONNECTED,
                detail="Drive or mount is not ready or disconnected.",
            )
        has_locked_child = False
        checked = 0
        with os.scandir(root_path) as it:
            for entry in it:
                checked += 1
                if entry.name.lower() in _PROTECTED_TOP_NAMES:
                    has_locked_child = True
                if entry.is_dir(follow_symlinks=False):
                    try:
                        with os.scandir(entry.path):
                            pass
                    except PermissionError:
                        has_locked_child = True
                    except OSError:
                        pass
                if checked >= 20:
                    break
        if has_locked_child:
            return DriveInfo(
                root=root_str,
                drive_type=drive_type,
                status=DriveStatus.PARTIALLY_ACCESSIBLE,
                detail="Accessible to current user; OS-protected system folders remain restricted.",
            )
        return DriveInfo(
            root=root_str,
            drive_type=drive_type,
            status=DriveStatus.ACCESSIBLE,
            detail="Accessible under current OS user permissions.",
        )
    except PermissionError as exc:
        return DriveInfo(
            root=root_str,
            drive_type=drive_type,
            status=DriveStatus.ACCESS_DENIED,
            detail=f"OS access denied: {exc}",
        )
    except OSError as exc:
        return DriveInfo(
            root=root_str,
            drive_type=drive_type,
            status=DriveStatus.DISCONNECTED,
            detail=f"Unavailable or disconnected ({exc})",
        )


def discover_drives() -> tuple[DriveInfo, ...]:
    """Dynamically discover all logical drives / mount points on this machine."""
    drives: list[DriveInfo] = []
    if os.name == "nt":
        try:
            mask = ctypes.windll.kernel32.GetLogicalDrives()
        except Exception:
            mask = 0
        for idx, letter in enumerate(string.ascii_uppercase):
            if mask and not (mask & (1 << idx)):
                continue
            if not mask and not Path(f"{letter}:\\").exists():
                continue
            root = f"{letter}:\\"
            try:
                dtype_id = ctypes.windll.kernel32.GetDriveTypeW(root)
            except Exception:
                dtype_id = 0
            if dtype_id == 1:  # DRIVE_NO_ROOT_DIR
                continue
            dtype = _DRIVE_TYPE_NAMES.get(dtype_id, "unknown")
            drives.append(probe_drive_status(Path(root), drive_type=dtype))
        return tuple(drives)

    # Non-Windows fallback
    drives.append(probe_drive_status(Path("/"), drive_type="fixed"))
    for base in (Path("/mnt"), Path("/media"), Path("/Volumes")):
        if base.is_dir():
            try:
                for child in sorted(base.iterdir()):
                    if child.is_dir():
                        drives.append(probe_drive_status(child, drive_type="removable"))
            except OSError:
                pass
    return tuple(drives)


def build_filesystem_index() -> FilesystemIndex:
    """Build a fresh snapshot of accessible drives and current user folders."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return FilesystemIndex(
        drives=discover_drives(),
        user_folders=discover_user_folders(),
        refreshed_at=ts,
    )
