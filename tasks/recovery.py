"""Controlled failure classification and bounded recovery engine for ZETRO tasks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from security.path_resolver import FilesystemContext, SmartPathResolver
from security.permissions import PermissionManager, resolve_windows_downloads_dir


class FailureCategory:
    """Canonical failure classifications for RecoveryEngine."""

    TEMPORARY = "TEMPORARY"
    MISSING_FILE = "MISSING_FILE"
    INVALID_PATH = "INVALID_PATH"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    UNSUPPORTED_OPERATION = "UNSUPPORTED_OPERATION"
    PROVIDER_FAILURE = "PROVIDER_FAILURE"
    TOOL_FAILURE = "TOOL_FAILURE"


@dataclass(frozen=True)
class RecoveryAction:
    """Safe, bounded recovery action proposed by RecoveryEngine."""

    recoverable: bool
    category: str
    reason: str
    tool_name: str = ""
    adjusted_args: dict[str, Any] | None = None
    searched_locations: tuple[str, ...] = ()


class RecoveryEngine:
    """Classifies step failures and proposes safe, non-destructive recovery actions."""

    def __init__(
        self,
        permission_manager: PermissionManager,
        path_resolver: SmartPathResolver | None = None,
        fs_context: FilesystemContext | None = None,
        max_recovery_attempts: int = 3,
    ) -> None:
        self._permissions = permission_manager
        self._resolver = path_resolver or SmartPathResolver(permission_manager)
        self._fs_context = fs_context
        self._max_attempts = max(0, min(max_recovery_attempts, 5))

    @staticmethod
    def signature(tool_name: str, args: dict[str, Any]) -> str:
        """Deterministic signature to prevent repeating identical failed operations."""
        return f"{tool_name}:{json.dumps(args, sort_keys=True, default=str)}"

    @staticmethod
    def classify_failure(error_msg: str, tool_name: str = "") -> str:
        """Classify an error string into a canonical FailureCategory."""
        low = (error_msg or "").lower()
        if any(tok in low for tok in ("permission denied", "not allowed", "outside approved", "requires approval", "access is denied", "protected windows")):
            return FailureCategory.PERMISSION_DENIED
        if any(tok in low for tok in ("unsupported", "operation mismatch", "unknown tool", "forbidden")):
            return FailureCategory.UNSUPPORTED_OPERATION
        if any(tok in low for tok in ("rate limit", "429", "timeout", "timed out", "temporarily unavailable", "503", "connection")):
            if "provider" in low or tool_name == "llm_summarize":
                return FailureCategory.PROVIDER_FAILURE
            return FailureCategory.TEMPORARY
        if any(tok in low for tok in ("provider", "api key", "authentication failed")):
            return FailureCategory.PROVIDER_FAILURE
        if any(tok in low for tok in ("not found", "does not exist", "no such file", "no matching", "0 match")):
            return FailureCategory.MISSING_FILE
        if any(tok in low for tok in ("invalid path", "is a directory", "is not a directory", "missing required argument", "invalid argument")):
            return FailureCategory.INVALID_PATH
        return FailureCategory.TOOL_FAILURE

    def plan_recovery(
        self,
        *,
        tool_name: str,
        failed_args: dict[str, Any],
        error_msg: str,
        attempt_index: int,
        tried_signatures: set[str],
    ) -> RecoveryAction:
        """Propose a safe recovery action or mark unrecoverable."""
        category = self.classify_failure(error_msg, tool_name=tool_name)

        if attempt_index >= self._max_attempts:
            return RecoveryAction(
                recoverable=False,
                category=category,
                reason=f"Recovery retry limit ({self._max_attempts}) reached.",
            )

        if category in (FailureCategory.PERMISSION_DENIED, FailureCategory.UNSUPPORTED_OPERATION):
            return RecoveryAction(
                recoverable=False,
                category=category,
                reason=f"Non-recoverable {category}: {error_msg}",
            )

        # 1. Search recovery: case-insensitive, extensionless, Downloads/Documents path, expanded scope
        if tool_name in {"search_files_by_name", "search_files", "search_files_by_extension", "search_files_by_content"}:
            return self._recover_search(
                tool_name=tool_name,
                failed_args=failed_args,
                category=category,
                tried_signatures=tried_signatures,
            )

        # 2. Path resolution recovery for file/dir tools on MISSING_FILE / INVALID_PATH
        if category in (FailureCategory.MISSING_FILE, FailureCategory.INVALID_PATH):
            for path_key in ("path", "source_path", "source"):
                raw_val = failed_args.get(path_key)
                if not isinstance(raw_val, str) or not raw_val.strip():
                    continue
                res = self._resolver.resolve_existing(raw_val, expected_kind="any")
                if res.resolved_path is not None:
                    candidate = dict(failed_args)
                    candidate[path_key] = str(res.resolved_path)
                    sig = self.signature(tool_name, candidate)
                    if sig not in tried_signatures:
                        tried_signatures.add(sig)
                        return RecoveryAction(
                            recoverable=True,
                            category=category,
                            reason=f"Resolved '{raw_val}' to '{res.resolved_path}'.",
                            tool_name=tool_name,
                            adjusted_args=candidate,
                        )

        # 3. Temporary / provider failures can retry once with same args if not yet retried beyond limit
        if category in (FailureCategory.TEMPORARY, FailureCategory.PROVIDER_FAILURE):
            return RecoveryAction(
                recoverable=True,
                category=category,
                reason=f"Retrying after transient {category.lower()}.",
                tool_name=tool_name,
                adjusted_args=dict(failed_args),
            )

        return RecoveryAction(
            recoverable=False,
            category=category,
            reason=f"No safe recovery available for {category}: {error_msg}",
        )

    def _recover_search(
        self,
        *,
        tool_name: str,
        failed_args: dict[str, Any],
        category: str,
        tried_signatures: set[str],
    ) -> RecoveryAction:
        searched: list[str] = []
        raw_dir = str(failed_args.get("directory", "") or "").strip()
        if raw_dir:
            searched.append(raw_dir)

        candidates: list[tuple[str, dict[str, Any]]] = []

        # Strategy A: If directory was a name like "Downloads" or invalid path, resolve real user folder
        if raw_dir:
            low_dir = raw_dir.lower()
            resolved_dir: Path | None = None
            if "download" in low_dir:
                resolved_dir = resolve_windows_downloads_dir()
            elif "document" in low_dir:
                resolved_dir = Path.home() / "Documents"
            elif "desktop" in low_dir:
                resolved_dir = Path.home() / "Desktop"
            else:
                res = self._resolver.resolve_existing(raw_dir, expected_kind="dir")
                if res.resolved_path is not None:
                    resolved_dir = res.resolved_path

            if resolved_dir is not None and resolved_dir.is_dir():
                c = dict(failed_args)
                c["directory"] = str(resolved_dir)
                if "exact_only" in c:
                    c["exact_only"] = False
                searched.append(str(resolved_dir))
                candidates.append((f"Resolved search directory to '{resolved_dir}'", c))

        # Strategy B: Case-insensitive / non-exact search in same directory
        if failed_args.get("exact_only") is True:
            c = dict(failed_args)
            c["exact_only"] = False
            candidates.append(("Relaxed exact_only to case-insensitive partial match", c))

        # Strategy C: Strip extension from filename query (e.g. "deep.txt" -> "deep")
        raw_query = str(failed_args.get("query", "") or "").strip()
        if raw_query and "." in raw_query:
            stem_query = re.sub(r"\.[a-zA-Z0-9]{1,8}\b", "", raw_query).strip()
            if stem_query and stem_query != raw_query:
                c = dict(failed_args)
                c["query"] = stem_query
                if "exact_only" in c:
                    c["exact_only"] = False
                candidates.append((f"Retrying search without file extension ('{stem_query}')", c))

        # Strategy D: Expand search scope to all permitted directories (directory="")
        if raw_dir:
            c = dict(failed_args)
            c["directory"] = ""
            if "exact_only" in c:
                c["exact_only"] = False
            allowed_desc = ", ".join(str(d) for d in self._permissions.allowed_dirs)
            searched.append(allowed_desc or "approved directories")
            candidates.append(("Expanded search across all permitted directories", c))

        for reason, cand_args in candidates:
            sig = self.signature(tool_name, cand_args)
            if sig not in tried_signatures:
                tried_signatures.add(sig)
                return RecoveryAction(
                    recoverable=True,
                    category=category,
                    reason=reason,
                    tool_name=tool_name,
                    adjusted_args=cand_args,
                    searched_locations=tuple(dict.fromkeys(searched)),
                )

        return RecoveryAction(
            recoverable=False,
            category=category,
            reason="All safe search recovery strategies exhausted.",
            searched_locations=tuple(dict.fromkeys(searched)),
        )
