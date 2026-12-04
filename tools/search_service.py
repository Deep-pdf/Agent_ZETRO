"""Incremental, bounded filesystem search service for ZETRO."""

from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import threading
from typing import Callable, Sequence

from security.filesystem_index import DriveStatus
from security.permissions import PermissionErrorDetail, PermissionManager

SEARCHABLE_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".py",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".csv",
        ".log",
        ".html",
        ".css",
        ".js",
        ".ts",
        ".example",
    }
)

_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        "$recycle.bin",
        "system volume information",
        "windows",
        "program files",
        "program files (x86)",
        "programdata",
    }
)

_SECRET_NAME_TOKENS: tuple[str, ...] = (
    ".env",
    "id_rsa",
    "id_ed25519",
    "credentials",
    "secret",
    "token",
    "password",
)

_SECRET_EXTENSIONS: frozenset[str] = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx"})


@dataclass(frozen=True)
class SearchResultSummary:
    """Bounded result from an incremental filesystem search."""

    matches: tuple[str, ...]
    directories_scanned: int
    files_scanned: int
    inaccessible_skipped: int
    cancelled: bool
    truncated: bool
    roots_searched: tuple[str, ...]


def _is_sensitive_filename(path: Path) -> bool:
    low = path.name.lower()
    if path.suffix.lower() in _SECRET_EXTENSIONS:
        return True
    if low == ".env" or (low.startswith(".env.") and low != ".env.example"):
        return True
    return any(tok in low for tok in _SECRET_NAME_TOKENS) and path.suffix.lower() in {
        ".json",
        ".ini",
        ".yaml",
        ".yml",
        ".txt",
        ".conf",
        ".cfg",
        "",
    }


def _parse_extensions(extensions: str | Sequence[str] | None) -> frozenset[str]:
    if not extensions:
        return frozenset()
    if isinstance(extensions, str):
        raw_items = [part.strip() for part in extensions.split(",")]
    else:
        raw_items = [str(part).strip() for part in extensions]
    normalized: set[str] = set()
    for item in raw_items:
        if not item:
            continue
        ext = item.lower() if item.startswith(".") else f".{item.lower()}"
        normalized.add(ext)
    return frozenset(normalized)


def search_filesystem(
    permission_manager: PermissionManager,
    pattern: str = "*",
    directory: str | None = None,
    extensions: str | Sequence[str] | None = None,
    content_query: str = "",
    max_results: int = 100,
    max_dirs: int = 10000,
    max_file_bytes: int = 262144,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, str], None] | None = None,
) -> SearchResultSummary:
    """Incrementally scan permitted roots without loading entire drives into memory."""
    pat = (pattern or "*").strip() or "*"
    ext_filter = _parse_extensions(extensions)
    query = (content_query or "").strip().lower()
    limit = max(1, min(int(max_results), 500))

    roots: list[Path] = []
    if directory and directory.strip() not in {"*", "GLOBAL", "global"}:
        validated = permission_manager.validate_path(directory.strip())
        if not validated.is_dir():
            raise ValueError(f"Not a directory: {validated}")
        roots.append(validated)
    elif permission_manager.is_global_scope:
        index = permission_manager.get_filesystem_index(refresh=True)
        for drv in index.drives:
            if drv.status in (DriveStatus.ACCESSIBLE, DriveStatus.PARTIALLY_ACCESSIBLE):
                roots.append(Path(drv.root))
    else:
        if permission_manager.allowed_dirs:
            roots.append(permission_manager.allowed_dirs[0])

    matches: list[str] = []
    visited_dirs: set[Path] = set()
    stack: list[Path] = list(reversed(roots))
    dirs_scanned = 0
    files_scanned = 0
    inaccessible_skipped = 0
    cancelled = False
    truncated = False

    while stack:
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        if dirs_scanned >= max_dirs or len(matches) >= limit:
            truncated = len(matches) >= limit or dirs_scanned >= max_dirs
            break

        current = stack.pop()
        try:
            resolved_dir = current.resolve()
        except OSError:
            inaccessible_skipped += 1
            continue

        if resolved_dir in visited_dirs:
            continue
        visited_dirs.add(resolved_dir)
        dirs_scanned += 1

        if on_progress is not None and dirs_scanned % 25 == 0:
            on_progress(dirs_scanned, str(current))

        try:
            with os.scandir(current) as it:
                entries = list(it)
        except PermissionError:
            inaccessible_skipped += 1
            continue
        except OSError:
            inaccessible_skipped += 1
            continue

        sub_dirs: list[Path] = []
        for entry in entries:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            entry_path = Path(entry.path)
            low_name = entry.name.lower()

            # Do not follow symlinks/junctions blindly; prevent loops and escapes
            try:
                is_link = entry.is_symlink()
            except OSError:
                is_link = True
            if is_link:
                continue

            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                inaccessible_skipped += 1
                continue

            if is_dir:
                if low_name in _EXCLUDED_DIR_NAMES:
                    continue
                sub_dirs.append(entry_path)
                continue

            files_scanned += 1
            if _is_sensitive_filename(entry_path):
                continue

            if ext_filter and entry_path.suffix.lower() not in ext_filter:
                continue

            if not fnmatch.fnmatch(low_name, pat.lower()):
                continue

            if query:
                if entry_path.suffix.lower() not in SEARCHABLE_TEXT_EXTENSIONS:
                    continue
                try:
                    if entry.stat(follow_symlinks=False).st_size > max_file_bytes:
                        continue
                    permission_manager.validate_path(str(entry_path))
                    text = entry_path.read_text(encoding="utf-8", errors="ignore")
                except (PermissionError, PermissionErrorDetail, OSError):
                    inaccessible_skipped += 1
                    continue
                if query not in text.lower():
                    continue

            matches.append(str(entry_path))
            if len(matches) >= limit:
                truncated = True
                break

        if cancelled or len(matches) >= limit:
            break

        for d in reversed(sorted(sub_dirs, key=lambda p: p.name.lower())):
            stack.append(d)

    return SearchResultSummary(
        matches=tuple(matches),
        directories_scanned=dirs_scanned,
        files_scanned=files_scanned,
        inaccessible_skipped=inaccessible_skipped,
        cancelled=cancelled,
        truncated=truncated,
        roots_searched=tuple(str(r) for r in roots),
    )
