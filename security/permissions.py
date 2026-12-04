"""Security and path permission enforcement for ZETRO tools."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable


class PermissionErrorDetail(PermissionError):
    """Raised when a tool violates ZETRO path or confirmation policies."""


def resolve_windows_downloads_dir() -> Path:
    """Resolve the current user's Windows Downloads directory."""
    return (Path.home() / "Downloads").resolve()


class PermissionManager:
    """Enforces directory allowlisting, symlink/traversal checks, and logging."""

    _BLOCKED_FILENAMES: frozenset[str] = frozenset({".env"})

    def __init__(
        self,
        allowed_dirs: Iterable[Path],
        require_confirmation: bool = True,
    ) -> None:
        self._allowed_dirs: tuple[Path, ...] = tuple(
            Path(d).expanduser().resolve() for d in allowed_dirs
        )
        self._require_confirmation = require_confirmation
        self._logger = logging.getLogger("zetro.security.permissions")

    @property
    def allowed_dirs(self) -> tuple[Path, ...]:
        """Return resolved approved directories."""
        return self._allowed_dirs

    @property
    def require_confirmation(self) -> bool:
        """Return True if destructive/overwrite actions require user approval."""
        return self._require_confirmation

    def validate_path(self, raw_path: str, base_dir: Path | None = None) -> Path:
        """Resolve `raw_path` and verify it stays strictly within `allowed_dirs`.

        Rejects path traversal escaping approved directories, symbolic links,
        and protected secret files such as `.env`.
        """
        if not raw_path or not raw_path.strip():
            raise PermissionErrorDetail("Path cannot be empty.")

        candidate = Path(raw_path.strip()).expanduser()
        if not candidate.is_absolute():
            anchor = base_dir.resolve() if base_dir is not None else self._allowed_dirs[0]
            candidate = anchor / candidate

        # Reject symlinks anywhere along the existing portion of the path
        check_part = candidate
        while True:
            if check_part.is_symlink():
                self._logger.warning("Blocked symlink path access: %s", candidate)
                raise PermissionErrorDetail(
                    f"Access denied: symbolic links are not permitted ({check_part})."
                )
            parent = check_part.parent
            if parent == check_part:
                break
            check_part = parent

        resolved = candidate.resolve()

        if resolved.name.lower() in self._BLOCKED_FILENAMES or resolved.name.lower().startswith(".env."):
            if resolved.name.lower() != ".env.example":
                self._logger.warning("Blocked access to protected secret file: %s", resolved)
                raise PermissionErrorDetail(
                    f"Access denied: '{resolved.name}' is a protected configuration file."
                )

        for allowed in self._allowed_dirs:
            try:
                resolved.relative_to(allowed)
                return resolved
            except ValueError:
                continue

        self._logger.warning("Blocked out-of-scope path access: %s", resolved)
        raise PermissionErrorDetail(
            f"Access denied: '{resolved}' is outside approved directories. "
            "Add it to ZETRO_ALLOWED_DIRS in .env to grant access."
        )

    def needs_approval(
        self,
        tool_requires_approval: bool,
        target_path: Path | None = None,
        overwrite: bool = False,
    ) -> bool:
        """Return True if this operation requires explicit user approval."""
        if not self._require_confirmation:
            return False
        if tool_requires_approval:
            return True
        if target_path is not None and overwrite and target_path.exists():
            return True
        return False

    def log_invocation(
        self,
        tool_name: str,
        success: bool,
        detail: str = "",
    ) -> None:
        """Audit-log every tool execution and outcome without secrets."""
        status = "SUCCESS" if success else "FAILED"
        self._logger.info("TOOL %s | %s | %s", tool_name, status, detail)
