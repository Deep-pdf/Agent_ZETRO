"""Centralized filesystem permission manager and audit log for ZETRO."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import stat
import threading
from typing import Iterable

from security.filesystem_index import (
    DriveInfo,
    DriveStatus,
    FilesystemIndex,
    build_filesystem_index,
    resolve_user_downloads_dir,
)


class PermissionMode:
    """Supported filesystem permission modes."""

    ASK_EVERY_TIME = "ASK EVERY TIME"
    PARTIAL_PERMISSION = "PARTIAL PERMISSION"
    FULL_CONTROL = "FULL CONTROL"
    FULL_CONTROL_DISPLAY = "FULL CONTROL — GLOBAL FILESYSTEM ACCESS"

    ALL_MODES: tuple[str, ...] = (
        ASK_EVERY_TIME,
        PARTIAL_PERMISSION,
        FULL_CONTROL,
    )

    DISPLAY_LABELS: dict[str, str] = {
        ASK_EVERY_TIME: ASK_EVERY_TIME,
        PARTIAL_PERMISSION: PARTIAL_PERMISSION,
        FULL_CONTROL: FULL_CONTROL_DISPLAY,
    }

    DESCRIPTIONS: dict[str, str] = {
        ASK_EVERY_TIME: "Requires explicit approval before every filesystem read, list, create, modify, delete, or overwrite.",
        PARTIAL_PERMISSION: "Allows listing, reading, creating directories, and creating new files in approved directories; requires approval to modify, delete, move, or overwrite.",
        FULL_CONTROL: "Global OS-user filesystem access across all accessible drives and user folders without ZETRO prompts; still respects Windows OS permissions (cannot elevate) and blocks protected system folders and secrets.",
    }

    @classmethod
    def normalize(cls, mode: str) -> str:
        text = (mode or "").strip()
        if text == cls.FULL_CONTROL_DISPLAY or text.upper().startswith("FULL CONTROL"):
            return cls.FULL_CONTROL
        return text


class FileOperation:
    """Canonical filesystem operation categories."""

    LIST = "list"
    READ = "read"
    CREATE_DIR = "create_dir"
    CREATE_FILE = "create_file"
    MODIFY = "modify"
    OVERWRITE = "overwrite"
    DELETE = "delete"
    MOVE = "move"
    NONE = "none"


@dataclass(frozen=True)
class PermissionLogEntry:
    """Single audited permission check or tool invocation."""

    timestamp: str
    operation: str
    path: str
    decision: str
    result: str


class PermissionErrorDetail(PermissionError):
    """Raised when a tool violates ZETRO path or permission policies."""


def resolve_windows_downloads_dir() -> Path:
    """Resolve the current user's Windows Downloads directory."""
    return resolve_user_downloads_dir()


def _is_reparse_or_symlink(path: Path) -> bool:
    """Detect POSIX/Windows symlinks and Windows NTFS junctions/reparse points."""
    if path.is_symlink():
        return True
    if os.name == "nt" and path.exists():
        try:
            attrs = os.lstat(path).st_file_attributes
            return bool(attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT)
        except OSError:
            return False
    return False


class PermissionManager:
    """Enforces directory allowlisting, mode policies, symlink/junction blocks, and logging."""

    _BLOCKED_FILENAMES: frozenset[str] = frozenset({".env"})
    _BLOCKED_EXTENSIONS: frozenset[str] = frozenset({".pem", ".key", ".pfx", ".p12"})
    _PROTECTED_PREFIXES: tuple[Path, ...] = (
        Path("C:/Windows"),
        Path("C:/Program Files"),
        Path("C:/Program Files (x86)"),
        Path("C:/ProgramData"),
    )

    def __init__(
        self,
        allowed_dirs: Iterable[Path],
        require_confirmation: bool = True,
        mode: str = PermissionMode.PARTIAL_PERMISSION,
        base_dir: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._allowed_dirs: list[Path] = self._dedupe_paths(allowed_dirs)
        self._base_dir = (
            base_dir.resolve()
            if base_dir is not None
            else (self._allowed_dirs[0] if self._allowed_dirs else Path.cwd().resolve())
        )
        self._require_confirmation = require_confirmation
        normalized = PermissionMode.normalize(mode)
        self._mode = normalized if normalized in PermissionMode.ALL_MODES else PermissionMode.PARTIAL_PERMISSION
        self._policy_version = 1
        self._activity_log: deque[PermissionLogEntry] = deque(maxlen=200)
        self._fs_index: FilesystemIndex | None = None
        self._logger = logging.getLogger("zetro.security.permissions")

    @staticmethod
    def _dedupe_paths(paths: Iterable[Path]) -> list[Path]:
        seen: set[Path] = set()
        result: list[Path] = []
        for p in paths:
            resolved = Path(p).expanduser().resolve()
            if resolved not in seen:
                seen.add(resolved)
                result.append(resolved)
        return result

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    @property
    def policy_version(self) -> int:
        with self._lock:
            return self._policy_version

    @property
    def allowed_dirs(self) -> tuple[Path, ...]:
        with self._lock:
            return tuple(self._allowed_dirs)

    @property
    def require_confirmation(self) -> bool:
        return self._require_confirmation

    @property
    def is_global_scope(self) -> bool:
        with self._lock:
            return self._mode == PermissionMode.FULL_CONTROL

    def refresh_filesystem_index(self) -> FilesystemIndex:
        """Dynamically re-scan OS drives and user profile folders."""
        idx = build_filesystem_index()
        with self._lock:
            self._fs_index = idx
        return idx

    def get_filesystem_index(self, refresh: bool = False) -> FilesystemIndex:
        """Return the cached filesystem index, or scan fresh if requested/unset."""
        with self._lock:
            cached = self._fs_index
        if refresh or cached is None:
            return self.refresh_filesystem_index()
        return cached

    def set_mode(self, mode: str) -> None:
        normalized = PermissionMode.normalize(mode)
        if normalized not in PermissionMode.ALL_MODES:
            raise ValueError(f"Unsupported permission mode: {mode}")
        with self._lock:
            self._mode = normalized
            self._policy_version += 1
        if normalized == PermissionMode.FULL_CONTROL:
            self.refresh_filesystem_index()
        self.record_activity("policy", normalized, "UPDATED", "Mode changed; active grants revoked")

    def add_directory(self, path: Path) -> Path:
        resolved = Path(path).expanduser().resolve()
        if self._is_protected_system_path(resolved):
            raise PermissionErrorDetail(
                f"Cannot approve protected Windows system location: {resolved}"
            )
        with self._lock:
            if resolved not in self._allowed_dirs:
                self._allowed_dirs.append(resolved)
                self._policy_version += 1
        self.record_activity("policy", str(resolved), "APPROVED_DIR", "Added directory")
        return resolved

    def remove_directory(self, path: Path) -> bool:
        resolved = Path(path).expanduser().resolve()
        with self._lock:
            if resolved in self._allowed_dirs:
                self._allowed_dirs.remove(resolved)
                self._policy_version += 1
                removed = True
            else:
                removed = False
        if removed:
            self.record_activity("policy", str(resolved), "REVOKED_DIR", "Removed directory")
        return removed

    def emergency_revoke(self) -> None:
        """Reset to ASK EVERY TIME and revoke all extra directories."""
        with self._lock:
            self._mode = PermissionMode.ASK_EVERY_TIME
            self._allowed_dirs = [self._base_dir]
            self._policy_version += 1
        self.record_activity(
            "policy",
            str(self._base_dir),
            "EMERGENCY_REVOKE",
            "Reset to ASK EVERY TIME and project root only",
        )

    def _is_protected_system_path(self, resolved: Path) -> bool:
        if os.name == "nt":
            for prefix in self._PROTECTED_PREFIXES:
                try:
                    resolved.relative_to(prefix)
                    return True
                except ValueError:
                    continue
        return False

    def validate_path(self, raw_path: str, base_dir: Path | None = None) -> Path:
        """Resolve `raw_path` and verify policy compliance (global in FULL CONTROL, allowlisted otherwise)."""
        if not raw_path or not raw_path.strip():
            raise PermissionErrorDetail("Path cannot be empty.")

        with self._lock:
            mode = self._mode
            allowed_snapshot = tuple(self._allowed_dirs)

        if mode != PermissionMode.FULL_CONTROL and not allowed_snapshot:
            raise PermissionErrorDetail("No approved directories are configured.")

        candidate = Path(raw_path.strip()).expanduser()
        if not candidate.is_absolute():
            if base_dir is not None:
                anchor = base_dir.resolve()
            elif allowed_snapshot:
                anchor = allowed_snapshot[0]
            else:
                anchor = self._base_dir
            candidate = anchor / candidate

        # Reject symlinks and Windows junctions anywhere along the path
        check_part = candidate
        while True:
            if _is_reparse_or_symlink(check_part):
                self._logger.warning("Blocked symlink/junction path access: %s", candidate)
                self.record_activity("validate", str(candidate), "DENIED", "Symlink/junction blocked")
                raise PermissionErrorDetail(
                    f"Access denied: symbolic links and junctions are not permitted ({check_part})."
                )
            parent = check_part.parent
            if parent == check_part:
                break
            check_part = parent

        resolved = candidate.resolve()

        if self._is_protected_system_path(resolved):
            self.record_activity("validate", str(resolved), "DENIED", "Protected system path")
            raise PermissionErrorDetail(
                f"Access denied: '{resolved}' is a protected Windows system location."
            )

        lower_name = resolved.name.lower()
        if (
            lower_name in self._BLOCKED_FILENAMES
            or (lower_name.startswith(".env.") and lower_name != ".env.example")
            or resolved.suffix.lower() in self._BLOCKED_EXTENSIONS
        ):
            self._logger.warning("Blocked access to protected secret file: %s", resolved)
            self.record_activity("validate", str(resolved), "DENIED", "Protected secret file")
            raise PermissionErrorDetail(
                f"Access denied: '{resolved.name}' is a protected configuration file / secret."
            )

        if mode == PermissionMode.FULL_CONTROL:
            return resolved

        for allowed in allowed_snapshot:
            try:
                resolved.relative_to(allowed)
                return resolved
            except ValueError:
                continue

        self._logger.warning("Blocked out-of-scope path access: %s", resolved)
        self.record_activity("validate", str(resolved), "DENIED", "Outside approved directories")
        raise PermissionErrorDetail(
            f"Access denied: '{resolved}' is outside approved directories. "
            "Add it in Settings -> Permission Control Center or ZETRO_ALLOWED_DIRS."
        )

    def requires_approval(
        self,
        operation: str,
        target_path: Path | None = None,
        overwrite: bool = False,
    ) -> tuple[bool, str]:
        """Evaluate whether `operation` requires explicit user approval under current mode."""
        if operation == FileOperation.NONE:
            return False, ""

        with self._lock:
            mode = self._mode

        exists = target_path.exists() if target_path is not None else False

        if mode == PermissionMode.ASK_EVERY_TIME:
            return True, f"ASK EVERY TIME mode requires approval for '{operation}'."

        if mode == PermissionMode.PARTIAL_PERMISSION:
            if operation in (FileOperation.MODIFY, FileOperation.DELETE, FileOperation.MOVE, FileOperation.OVERWRITE):
                return True, f"PARTIAL PERMISSION requires approval for '{operation}'."
            if operation == FileOperation.CREATE_FILE and (exists or overwrite):
                return True, "PARTIAL PERMISSION requires approval before overwriting an existing file."
            return False, ""

        # FULL_CONTROL inside approved directories
        return False, ""

    def record_activity(
        self,
        operation: str,
        path: str,
        decision: str,
        result: str,
    ) -> None:
        """Record a permission decision/outcome without secrets or file contents."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        entry = PermissionLogEntry(
            timestamp=ts,
            operation=operation,
            path=path,
            decision=decision,
            result=result,
        )
        with self._lock:
            self._activity_log.append(entry)
        self._logger.info("PERM %s | %s | %s | %s", operation, decision, path, result)

    def get_activity_log(self, limit: int = 50) -> list[PermissionLogEntry]:
        with self._lock:
            items = list(self._activity_log)
        return items[-max(1, limit):][::-1]

    def log_invocation(
        self,
        tool_name: str,
        success: bool,
        detail: str = "",
        path: str = "",
    ) -> None:
        """Audit-log every tool execution and outcome without secrets."""
        decision = "ALLOWED" if success else "BLOCKED/FAILED"
        self.record_activity(tool_name, path or "-", decision, detail or ("ok" if success else "failed"))
