"""Safe, permission-enforced built-in tools for ZETRO."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import shutil
import sys

from security.permissions import FileOperation, PermissionManager
from tools.registry import ToolParameter, ToolRegistry, ToolResult, ToolSpec
from tools.search_service import (
    SEARCHABLE_TEXT_EXTENSIONS,
    SearchQuery,
    parse_search_query,
    search_filesystem,
    search_filesystem_smart,
)

SUPPORTED_TEXT_EXTENSIONS: frozenset[str] = SEARCHABLE_TEXT_EXTENSIONS


def _tool_list_directory(
    permission_manager: PermissionManager,
    path: str = ".",
) -> ToolResult:
    target = permission_manager.validate_path(path)
    if not target.exists():
        return ToolResult(success=False, error=f"Directory does not exist: {target}")
    if not target.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {target}")

    entries: list[dict[str, str]] = []
    try:
        children = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:150]
    except PermissionError as exc:
        return ToolResult(success=False, error=f"OS access denied listing '{target}': {exc}")
    except OSError as exc:
        return ToolResult(success=False, error=f"Failed to list '{target}': {exc}")

    for child in children:
        if child.is_symlink():
            continue
        entries.append(
            {
                "name": child.name,
                "type": "dir" if child.is_dir() else "file",
            }
        )
    return ToolResult(success=True, output={"directory": str(target), "entries": entries})


def _tool_search_files(
    permission_manager: PermissionManager,
    pattern: str = "*",
    directory: str = ".",
    extensions: str = "",
    content_query: str = "",
) -> ToolResult:
    if not pattern.strip() and not content_query.strip() and not extensions.strip():
        return ToolResult(success=False, error="Search pattern, extensions, or content_query is required.")
    summary = search_filesystem(
        permission_manager=permission_manager,
        pattern=pattern or "*",
        directory=directory,
        extensions=extensions,
        content_query=content_query,
    )
    return ToolResult(
        success=True,
        output={
            "directory": directory,
            "pattern": pattern,
            "matches": list(summary.matches),
            "items": [item.to_dict() for item in summary.items],
            "directories_scanned": summary.directories_scanned,
            "files_scanned": summary.files_scanned,
            "inaccessible_skipped": summary.inaccessible_skipped,
            "skipped_locations": list(summary.skipped_locations),
            "incomplete_search": summary.incomplete_search,
            "truncated": summary.truncated,
            "roots_searched": list(summary.roots_searched),
        },
    )


def _format_smart_search_result(summary, extra: dict[str, object] | None = None) -> ToolResult:
    payload: dict[str, object] = {
        "matches": list(summary.matches),
        "items": [item.to_dict() for item in summary.items],
        "directories_scanned": summary.directories_scanned,
        "files_scanned": summary.files_scanned,
        "inaccessible_skipped": summary.inaccessible_skipped,
        "skipped_locations": list(summary.skipped_locations),
        "incomplete_search": summary.incomplete_search,
        "truncated": summary.truncated,
        "roots_searched": list(summary.roots_searched),
    }
    if extra:
        payload.update(extra)
    return ToolResult(success=True, output=payload)


def _tool_search_files_by_name(
    permission_manager: PermissionManager,
    query: str,
    directory: str = "",
    exact_only: bool = False,
) -> ToolResult:
    if not query.strip():
        return ToolResult(success=False, error="Search query is required.")
    parsed = parse_search_query(query)
    if exact_only and not parsed.exact_only:
        parsed = SearchQuery(
            filename=parsed.filename,
            extension=parsed.extension,
            file_type=parsed.file_type,
            location=parsed.location,
            content_query=parsed.content_query,
            exact_only=True,
            search_kind=parsed.search_kind,
        )
    summary = search_filesystem_smart(
        permission_manager=permission_manager,
        query=parsed,
        directory=directory.strip() or None,
    )
    return _format_smart_search_result(
        summary,
        extra={
            "query": query,
            "directory": directory.strip() or parsed.location,
            "parsed_query": {
                "filename": parsed.filename,
                "extension": parsed.extension,
                "file_type": parsed.file_type,
                "location": parsed.location,
                "exact_only": parsed.exact_only,
                "search_kind": parsed.search_kind,
            },
        },
    )


def _tool_search_files_by_extension(
    permission_manager: PermissionManager,
    extensions: str,
    directory: str = "",
    filename_hint: str = "",
) -> ToolResult:
    if not extensions.strip():
        return ToolResult(success=False, error="At least one extension is required.")
    summary = search_filesystem_smart(
        permission_manager=permission_manager,
        pattern=filename_hint.strip() or "*",
        directory=directory.strip() or None,
        extensions=extensions,
    )
    return _format_smart_search_result(
        summary,
        extra={"extensions": extensions, "directory": directory.strip(), "filename_hint": filename_hint.strip()},
    )


def _tool_search_files_by_content(
    permission_manager: PermissionManager,
    content_query: str,
    directory: str = "",
    extensions: str = "",
    filename_hint: str = "",
) -> ToolResult:
    if not content_query.strip():
        return ToolResult(success=False, error="content_query is required.")
    summary = search_filesystem_smart(
        permission_manager=permission_manager,
        pattern=filename_hint.strip() or "*",
        directory=directory.strip() or None,
        extensions=extensions,
        content_query=content_query,
    )
    return _format_smart_search_result(
        summary,
        extra={"content_query": content_query, "directory": directory.strip(), "extensions": extensions},
    )


def _tool_get_file_metadata(
    permission_manager: PermissionManager,
    path: str,
) -> ToolResult:
    target = permission_manager.validate_path(path)
    if not target.exists():
        return ToolResult(success=False, error=f"Path not found: {target}")
    st = target.stat()
    return ToolResult(
        success=True,
        output={
            "path": str(target),
            "name": target.name,
            "stem": target.stem,
            "extension": target.suffix.lower(),
            "is_file": target.is_file(),
            "is_dir": target.is_dir(),
            "size_bytes": st.st_size,
            "modified_iso": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "created_iso": datetime.fromtimestamp(st.st_ctime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )


def _tool_read_file(
    permission_manager: PermissionManager,
    path: str,
    max_chars: int = 8000,
) -> ToolResult:
    target = permission_manager.validate_path(path)
    if not target.is_file():
        return ToolResult(success=False, error=f"File not found: {target}")

    suffix = target.suffix.lower()
    if suffix and suffix not in SUPPORTED_TEXT_EXTENSIONS:
        return ToolResult(
            success=False,
            error=f"Unsupported file extension '{suffix}'. Allowed: {', '.join(sorted(SUPPORTED_TEXT_EXTENSIONS))}",
        )

    limit = max(200, min(max_chars, 20000))
    content = target.read_text(encoding="utf-8")
    truncated = len(content) > limit
    return ToolResult(
        success=True,
        output={
            "path": str(target),
            "truncated": truncated,
            "content": content[:limit],
        },
    )


def _tool_create_directory(
    permission_manager: PermissionManager,
    path: str,
) -> ToolResult:
    target = permission_manager.validate_path(path)
    if target.exists():
        if target.is_dir():
            return ToolResult(
                success=False,
                error=f"Directory already exists: '{target}'. Will not overwrite or rename.",
            )
        return ToolResult(success=False, error=f"A file already exists at '{target}'.")

    if not target.parent.is_dir():
        return ToolResult(
            success=False,
            error=f"Parent directory does not exist: '{target.parent}'.",
        )

    target.mkdir(parents=False, exist_ok=False)
    if not target.is_dir():
        return ToolResult(
            success=False,
            error=f"Directory creation could not be verified at '{target}'.",
        )

    return ToolResult(
        success=True,
        output={"path": str(target), "created": True},
        files_changed=(str(target),),
    )


def _tool_create_text_file(
    permission_manager: PermissionManager,
    path: str,
    content: str,
    overwrite: bool = False,
) -> ToolResult:
    target = permission_manager.validate_path(path)
    suffix = target.suffix.lower()
    if suffix and suffix not in SUPPORTED_TEXT_EXTENSIONS:
        return ToolResult(
            success=False,
            error=f"Unsupported file extension '{suffix}'.",
        )

    if target.exists() and not overwrite:
        return ToolResult(
            success=False,
            error=f"File already exists at '{target}' and overwrite=False.",
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    if not target.is_file():
        return ToolResult(success=False, error=f"File creation could not be verified at '{target}'.")
    return ToolResult(
        success=True,
        output={"path": str(target), "bytes_written": len(content.encode("utf-8"))},
        files_changed=(str(target),),
    )


def _tool_edit_text_file(
    permission_manager: PermissionManager,
    path: str,
    target_text: str,
    replacement_text: str,
) -> ToolResult:
    """Replace an exact existing text section inside a supported text file."""
    target = permission_manager.validate_path(path)
    if not target.is_file():
        return ToolResult(success=False, error=f"File not found (will not create a new file): {target}")
    suffix = target.suffix.lower()
    if suffix and suffix not in SUPPORTED_TEXT_EXTENSIONS:
        return ToolResult(success=False, error=f"Unsupported file extension '{suffix}'.")
    if not target_text:
        return ToolResult(
            success=False,
            error="target_text is required for partial replacement. Use overwrite_file to replace entire file contents.",
        )

    original = target.read_text(encoding="utf-8")
    if target_text not in original:
        return ToolResult(success=False, error=f"Target text '{target_text}' not found in '{target}'.")
    updated = original.replace(target_text, replacement_text, 1)

    target.write_text(updated, encoding="utf-8")
    verified = target.read_text(encoding="utf-8")
    if verified != updated:
        return ToolResult(success=False, error=f"Edit verification failed for '{target}'.")
    return ToolResult(
        success=True,
        output={"path": str(target), "edited": True, "verified_content": verified},
        files_changed=(str(target),),
    )


def _tool_overwrite_file(
    permission_manager: PermissionManager,
    path: str,
    new_content: str,
) -> ToolResult:
    """Replace the entire contents of an existing supported text file and verify."""
    target = permission_manager.validate_path(path)
    if not target.exists():
        return ToolResult(success=False, error=f"File not found (will not create a new file): {target}")
    if not target.is_file():
        return ToolResult(success=False, error=f"Target is not a regular file: {target}")
    suffix = target.suffix.lower()
    if suffix and suffix not in SUPPORTED_TEXT_EXTENSIONS:
        return ToolResult(success=False, error=f"Unsupported file extension '{suffix}'.")

    previous = target.read_text(encoding="utf-8")
    target.write_text(new_content, encoding="utf-8")
    verified = target.read_text(encoding="utf-8")
    if verified != new_content:
        return ToolResult(success=False, error=f"Overwrite verification failed for '{target}'.")
    return ToolResult(
        success=True,
        output={
            "path": str(target),
            "overwritten": True,
            "previous_bytes": len(previous.encode("utf-8")),
            "new_bytes": len(new_content.encode("utf-8")),
            "sha256": _compute_sha256(target),
            "verified_content": verified,
        },
        files_changed=(str(target),),
    )


def _tool_append_file(
    permission_manager: PermissionManager,
    path: str,
    content: str,
) -> ToolResult:
    """Append text to the end of an existing supported text file and verify."""
    target = permission_manager.validate_path(path)
    if not target.is_file():
        return ToolResult(success=False, error=f"File not found: {target}")
    suffix = target.suffix.lower()
    if suffix and suffix not in SUPPORTED_TEXT_EXTENSIONS:
        return ToolResult(success=False, error=f"Unsupported file extension '{suffix}'.")

    original = target.read_text(encoding="utf-8")
    updated = original + content
    target.write_text(updated, encoding="utf-8")
    verified = target.read_text(encoding="utf-8")
    if verified != updated:
        return ToolResult(success=False, error=f"Append verification failed for '{target}'.")
    return ToolResult(
        success=True,
        output={"path": str(target), "appended": True, "verified_content": verified},
        files_changed=(str(target),),
    )


def _tool_copy_file(
    permission_manager: PermissionManager,
    source_path: str,
    destination_directory: str,
    new_name: str = "",
    overwrite: bool = False,
) -> ToolResult:
    """Copy an existing file into `destination_directory` and verify SHA-256 integrity."""
    src = permission_manager.validate_path(source_path)
    dest_dir = permission_manager.validate_path(destination_directory)
    if not src.is_file():
        return ToolResult(success=False, error=f"Source file not found: {src}")
    if not dest_dir.is_dir():
        return ToolResult(success=False, error=f"Destination directory not found: {dest_dir}")

    leaf = _validate_new_leaf_name(new_name) if new_name.strip() else src.name
    if new_name.strip() and src.suffix and not Path(leaf).suffix:
        leaf = f"{leaf}{src.suffix}"

    _ = permission_manager.validate_path(str(dest_dir / leaf))
    dst = dest_dir / leaf
    if dst.exists() and not overwrite:
        return ToolResult(success=False, error=f"Destination file already exists: {dst}")

    sha_before = _compute_sha256(src)
    shutil.copy2(str(src), str(dst))

    if not dst.is_file():
        return ToolResult(success=False, error=f"Copy verification failed: '{dst}' does not exist.")
    if not src.is_file():
        return ToolResult(success=False, error=f"Source file missing after copy: '{src}'.")
    sha_after = _compute_sha256(dst)
    if sha_after != sha_before:
        return ToolResult(success=False, error=f"Copy integrity verification failed (SHA-256 mismatch for '{dst}').")

    return ToolResult(
        success=True,
        output={
            "source_path": str(src),
            "destination_path": str(dst),
            "filename": dst.name,
            "sha256": sha_after,
            "sha256_verified": True,
            "verification": "PASSED",
        },
        files_changed=(str(dst),),
    )


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_new_leaf_name(new_name: str) -> str:
    cleaned = (new_name or "").strip()
    if not cleaned:
        raise ValueError("New name cannot be empty.")
    if "/" in cleaned or "\\" in cleaned:
        raise ValueError("New name must be a filename/folder name only, not a path.")
    if cleaned in {".", ".."} or any(ch in cleaned for ch in '<>:"|?*'):
        raise ValueError(f"Invalid filename/folder name: '{cleaned}'.")
    return cleaned


def _tool_rename_file(
    permission_manager: PermissionManager,
    source_path: str,
    new_name: str,
) -> ToolResult:
    src = permission_manager.validate_path(source_path)
    if not src.exists():
        return ToolResult(success=False, error=f"Source file not found: {src}")
    if not src.is_file():
        return ToolResult(success=False, error=f"Source is not a file: {src}")

    clean_name = _validate_new_leaf_name(new_name)
    if src.suffix and not Path(clean_name).suffix:
        clean_name = f"{clean_name}{src.suffix}"

    _ = permission_manager.validate_path(str(src.parent / clean_name))
    dst = src.parent / clean_name
    case_only = src.name.lower() == dst.name.lower() and src.name != dst.name
    if dst.exists() and not case_only:
        return ToolResult(success=False, error=f"Destination file already exists: {dst}")
    if src.name == dst.name:
        return ToolResult(success=False, error=f"Source and destination names are identical: {dst.name}")

    orig_name = src.name
    orig_path = str(src)
    sha_before = _compute_sha256(src)
    stat_before = src.stat()

    src.rename(dst)

    if not dst.is_file():
        return ToolResult(success=False, error=f"Rename verification failed: '{dst}' does not exist.")
    if not case_only and Path(orig_path).exists():
        return ToolResult(success=False, error=f"Rename verification failed: old path '{orig_path}' still exists.")

    sha_after = _compute_sha256(dst)
    if sha_after != sha_before:
        return ToolResult(
            success=False,
            error=f"Content integrity verification failed after rename (SHA-256 mismatch for '{dst}').",
        )

    stat_after = dst.stat()
    same_inode = (
        stat_before.st_ino != 0
        and stat_before.st_ino == stat_after.st_ino
        and stat_before.st_dev == stat_after.st_dev
    )
    return ToolResult(
        success=True,
        output={
            "original_filename": orig_name,
            "new_filename": dst.name,
            "original_path": orig_path,
            "new_path": str(dst),
            "sha256": sha_after,
            "sha256_verified": True,
            "same_inode": same_inode,
            "verification": "PASSED",
        },
        files_changed=(str(dst),),
    )


def _tool_rename_directory(
    permission_manager: PermissionManager,
    source_path: str,
    new_name: str,
) -> ToolResult:
    src = permission_manager.validate_path(source_path)
    if not src.exists():
        return ToolResult(success=False, error=f"Source directory not found: {src}")
    if not src.is_dir():
        return ToolResult(success=False, error=f"Source is not a directory: {src}")

    clean_name = _validate_new_leaf_name(new_name)
    _ = permission_manager.validate_path(str(src.parent / clean_name))
    dst = src.parent / clean_name
    case_only = src.name.lower() == dst.name.lower() and src.name != dst.name
    if dst.exists() and not case_only:
        return ToolResult(success=False, error=f"Destination directory already exists: {dst}")
    if src.name == dst.name:
        return ToolResult(success=False, error=f"Source and destination names are identical: {dst.name}")

    orig_name = src.name
    orig_path = str(src)
    src.rename(dst)

    if not dst.is_dir():
        return ToolResult(success=False, error=f"Directory rename verification failed: '{dst}' does not exist.")
    if not case_only and Path(orig_path).exists():
        return ToolResult(success=False, error=f"Directory rename verification failed: '{orig_path}' still exists.")

    return ToolResult(
        success=True,
        output={
            "original_name": orig_name,
            "new_name": dst.name,
            "original_path": orig_path,
            "new_path": str(dst),
            "verification": "PASSED",
        },
        files_changed=(str(dst),),
    )


def _tool_move_file(
    permission_manager: PermissionManager,
    source_path: str,
    destination_directory: str,
    overwrite: bool = False,
) -> ToolResult:
    src = permission_manager.validate_path(source_path)
    dest_dir = permission_manager.validate_path(destination_directory)
    if not src.is_file():
        return ToolResult(success=False, error=f"Source file not found: {src}")
    if not dest_dir.is_dir():
        return ToolResult(success=False, error=f"Destination directory not found: {dest_dir}")

    dst = permission_manager.validate_path(str(dest_dir / src.name))
    if dst.exists() and not overwrite:
        return ToolResult(success=False, error=f"Destination file already exists: {dst}")

    orig_path = str(src)
    sha_before = _compute_sha256(src)
    shutil.move(str(src), str(dst))
    if not dst.is_file() or Path(orig_path).exists():
        return ToolResult(success=False, error=f"File move verification failed: '{orig_path}' -> '{dst}'.")
    sha_after = _compute_sha256(dst)
    if sha_after != sha_before:
        return ToolResult(success=False, error=f"SHA-256 verification failed after moving '{dst}'.")

    return ToolResult(
        success=True,
        output={
            "original_path": orig_path,
            "new_path": str(dst),
            "sha256": sha_after,
            "sha256_verified": True,
            "verification": "PASSED",
        },
        files_changed=(str(dst),),
    )


def _tool_move_directory(
    permission_manager: PermissionManager,
    source_path: str,
    destination_directory: str,
    overwrite: bool = False,
) -> ToolResult:
    src = permission_manager.validate_path(source_path)
    dest_dir = permission_manager.validate_path(destination_directory)
    if not src.is_dir():
        return ToolResult(success=False, error=f"Source directory not found: {src}")
    if not dest_dir.is_dir():
        return ToolResult(success=False, error=f"Destination directory not found: {dest_dir}")
    try:
        dest_dir.relative_to(src)
        return ToolResult(success=False, error="Cannot move a directory inside itself.")
    except ValueError:
        pass

    dst = permission_manager.validate_path(str(dest_dir / src.name))
    if dst.exists() and not overwrite:
        return ToolResult(success=False, error=f"Destination directory already exists: {dst}")

    orig_path = str(src)
    shutil.move(str(src), str(dst))
    if not dst.is_dir() or Path(orig_path).exists():
        return ToolResult(success=False, error=f"Directory move verification failed: '{orig_path}' -> '{dst}'.")

    return ToolResult(
        success=True,
        output={
            "original_path": orig_path,
            "new_path": str(dst),
            "verification": "PASSED",
        },
        files_changed=(str(dst),),
    )


def _tool_move_path(
    permission_manager: PermissionManager,
    source: str,
    destination: str,
    overwrite: bool = False,
) -> ToolResult:
    src = permission_manager.validate_path(source)
    dst = permission_manager.validate_path(destination)
    if not src.exists():
        return ToolResult(success=False, error=f"Source does not exist: {src}")
    if dst.exists() and not overwrite:
        return ToolResult(success=False, error=f"Destination already exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    if not dst.exists() or src.exists():
        return ToolResult(success=False, error=f"Move verification failed: '{src}' -> '{dst}'.")
    return ToolResult(
        success=True,
        output={"source": str(src), "destination": str(dst), "moved": True},
        files_changed=(str(dst),),
    )


def _tool_delete_file(
    permission_manager: PermissionManager,
    path: str,
) -> ToolResult:
    target = permission_manager.validate_path(path)
    if not target.exists():
        return ToolResult(success=False, error=f"File not found: {target}")
    if target.is_dir():
        return ToolResult(success=False, error=f"Refusing to delete directory with delete_file: {target}")
    os.remove(target)
    if target.exists():
        return ToolResult(success=False, error=f"File deletion could not be verified: {target}")
    return ToolResult(
        success=True,
        output={"path": str(target), "deleted": True},
        files_changed=(str(target),),
    )


def _tool_get_system_info(permission_manager: PermissionManager) -> ToolResult:
    info: dict[str, object] = {
        "os": f"{platform.system()} {platform.release()}",
        "version": platform.version(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "permission_mode": permission_manager.mode,
        "global_scope": permission_manager.is_global_scope,
        "approved_dirs": [str(d) for d in permission_manager.allowed_dirs],
    }
    if permission_manager.is_global_scope:
        idx = permission_manager.get_filesystem_index(refresh=True)
        info["discovered_drives"] = [
            {"root": d.root, "type": d.drive_type, "status": d.status}
            for d in idx.drives
        ]
        info["user_folders"] = {k: str(v) for k, v in idx.user_folders.items()}
    return ToolResult(success=True, output=info)


def _tool_get_datetime(permission_manager: PermissionManager) -> ToolResult:
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    return ToolResult(
        success=True,
        output={
            "local_iso": now_local.isoformat(timespec="seconds"),
            "utc_iso": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "weekday": now_local.strftime("%A"),
        },
    )


def create_default_registry(browser_engine: Any | None = None) -> ToolRegistry:
    """Build and return a ToolRegistry populated with ZETRO's safe Phase 8+ tools."""
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="list_directory",
            description="List files and folders inside an approved directory.",
            parameters=(
                ToolParameter("path", str, required=False, description="Directory path", default="."),
            ),
            operation_type=FileOperation.LIST,
            path_arg_name="path",
            handler=_tool_list_directory,
        )
    )
    registry.register(
        ToolSpec(
            name="search_files",
            description="Search filenames and optional text content in a directory or globally ('*') in FULL CONTROL mode.",
            parameters=(
                ToolParameter("pattern", str, required=False, description="Filename pattern e.g. *.py", default="*"),
                ToolParameter("directory", str, required=False, description="Root directory or '*' for global", default="."),
                ToolParameter("extensions", str, required=False, description="Comma-separated extensions e.g. .py,.txt", default=""),
                ToolParameter("content_query", str, required=False, description="Optional text to search inside files", default=""),
            ),
            operation_type=FileOperation.LIST,
            path_arg_name="directory",
            handler=_tool_search_files,
        )
    )
    registry.register(
        ToolSpec(
            name="search_files_by_name",
            description="Smart ranked search for files by natural-language query or filename (handles spaces, underscores, case, and optional extension/location).",
            parameters=(
                ToolParameter("query", str, required=True, description="Filename or natural-language search query, e.g. 'deep.txt' or 'deep'"),
                ToolParameter("directory", str, required=False, description="Optional directory, user folder ('Downloads', 'Desktop', 'Documents'), or '*' for staged search", default=""),
                ToolParameter("exact_only", bool, required=False, description="Require exact filename or exact stem match", default=False),
            ),
            operation_type=FileOperation.LIST,
            path_arg_name="directory",
            handler=_tool_search_files_by_name,
        )
    )
    registry.register(
        ToolSpec(
            name="search_files_by_extension",
            description="Search for files matching one or more extensions (e.g. '.txt,.md').",
            parameters=(
                ToolParameter("extensions", str, required=True, description="Comma-separated extensions e.g. '.txt,.py'"),
                ToolParameter("directory", str, required=False, description="Optional directory, user folder, or '*'", default=""),
                ToolParameter("filename_hint", str, required=False, description="Optional filename or stem filter", default=""),
            ),
            operation_type=FileOperation.LIST,
            path_arg_name="directory",
            handler=_tool_search_files_by_extension,
        )
    )
    registry.register(
        ToolSpec(
            name="search_files_by_content",
            description="Search inside text files for a matching phrase or word.",
            parameters=(
                ToolParameter("content_query", str, required=True, description="Text or phrase to search inside files"),
                ToolParameter("directory", str, required=False, description="Optional directory, user folder, or '*'", default=""),
                ToolParameter("extensions", str, required=False, description="Optional comma-separated extensions e.g. '.txt,.py'", default=""),
                ToolParameter("filename_hint", str, required=False, description="Optional filename filter", default=""),
            ),
            operation_type=FileOperation.LIST,
            path_arg_name="directory",
            handler=_tool_search_files_by_content,
        )
    )
    registry.register(
        ToolSpec(
            name="get_file_metadata",
            description="Inspect size, timestamps, extension, and type of an existing file or directory.",
            parameters=(
                ToolParameter("path", str, required=True, description="File or directory path"),
            ),
            operation_type=FileOperation.READ,
            path_arg_name="path",
            handler=_tool_get_file_metadata,
        )
    )
    registry.register(
        ToolSpec(
            name="read_file",
            description="Read a supported text file inside an approved directory.",
            parameters=(
                ToolParameter("path", str, required=True, description="File path to read"),
                ToolParameter("max_chars", int, required=False, description="Max characters", default=8000),
            ),
            operation_type=FileOperation.READ,
            path_arg_name="path",
            handler=_tool_read_file,
        )
    )
    registry.register(
        ToolSpec(
            name="create_directory",
            description="Create a directory inside an approved location.",
            parameters=(
                ToolParameter("path", str, required=True, description="Directory path to create"),
            ),
            operation_type=FileOperation.CREATE_DIR,
            path_arg_name="path",
            handler=_tool_create_directory,
        )
    )
    registry.register(
        ToolSpec(
            name="create_text_file",
            description="Create a new text file (or overwrite if approved).",
            parameters=(
                ToolParameter("path", str, required=True, description="Target file path"),
                ToolParameter("content", str, required=True, description="Text content to write"),
                ToolParameter("overwrite", bool, required=False, description="Allow overwrite", default=False),
            ),
            operation_type=FileOperation.CREATE_FILE,
            path_arg_name="path",
            handler=_tool_create_text_file,
        )
    )
    registry.register(
        ToolSpec(
            name="edit_text_file",
            description="Replace a specific existing section of text (target_text -> replacement_text) inside an existing file.",
            parameters=(
                ToolParameter("path", str, required=True, description="Target file path"),
                ToolParameter("target_text", str, required=True, description="Exact existing text to replace"),
                ToolParameter("replacement_text", str, required=True, description="Replacement text"),
            ),
            operation_type=FileOperation.MODIFY,
            path_arg_name="path",
            handler=_tool_edit_text_file,
        )
    )
    registry.register(
        ToolSpec(
            name="overwrite_file",
            description="Replace the entire contents of an existing supported text file with new_content.",
            parameters=(
                ToolParameter("path", str, required=True, description="Existing file path"),
                ToolParameter("new_content", str, required=True, description="Complete new file contents"),
            ),
            operation_type=FileOperation.OVERWRITE,
            path_arg_name="path",
            handler=_tool_overwrite_file,
        )
    )
    registry.register(
        ToolSpec(
            name="append_file",
            description="Append text content to the end of an existing supported text file.",
            parameters=(
                ToolParameter("path", str, required=True, description="Existing file path"),
                ToolParameter("content", str, required=True, description="Text content to append"),
            ),
            operation_type=FileOperation.MODIFY,
            path_arg_name="path",
            handler=_tool_append_file,
        )
    )
    registry.register(
        ToolSpec(
            name="copy_file",
            description="Copy an existing file into destination_directory while preserving filename and verifying SHA-256.",
            parameters=(
                ToolParameter("source_path", str, required=True, description="Existing source file path"),
                ToolParameter("destination_directory", str, required=True, description="Target directory path"),
                ToolParameter("new_name", str, required=False, description="Optional new filename", default=""),
                ToolParameter("overwrite", bool, required=False, description="Allow overwriting existing destination", default=False),
            ),
            operation_type=FileOperation.CREATE_FILE,
            path_arg_name="source_path",
            handler=_tool_copy_file,
        )
    )
    registry.register(
        ToolSpec(
            name="rename_file",
            description="Rename an existing file in place without modifying its contents.",
            parameters=(
                ToolParameter("source_path", str, required=True, description="Existing file path"),
                ToolParameter("new_name", str, required=True, description="New filename (not a full path)"),
            ),
            operation_type=FileOperation.MOVE,
            path_arg_name="source_path",
            handler=_tool_rename_file,
        )
    )
    registry.register(
        ToolSpec(
            name="rename_directory",
            description="Rename an existing directory in place.",
            parameters=(
                ToolParameter("source_path", str, required=True, description="Existing directory path"),
                ToolParameter("new_name", str, required=True, description="New folder name"),
            ),
            operation_type=FileOperation.MOVE,
            path_arg_name="source_path",
            handler=_tool_rename_directory,
        )
    )
    registry.register(
        ToolSpec(
            name="move_file",
            description="Move a file into an existing destination directory without changing its content.",
            parameters=(
                ToolParameter("source_path", str, required=True, description="Existing file path"),
                ToolParameter("destination_directory", str, required=True, description="Target directory path"),
                ToolParameter("overwrite", bool, required=False, description="Allow overwrite", default=False),
            ),
            operation_type=FileOperation.MOVE,
            path_arg_name="source_path",
            handler=_tool_move_file,
        )
    )
    registry.register(
        ToolSpec(
            name="move_directory",
            description="Move a directory into another existing directory.",
            parameters=(
                ToolParameter("source_path", str, required=True, description="Existing directory path"),
                ToolParameter("destination_directory", str, required=True, description="Target parent directory"),
                ToolParameter("overwrite", bool, required=False, description="Allow overwrite", default=False),
            ),
            operation_type=FileOperation.MOVE,
            path_arg_name="source_path",
            handler=_tool_move_directory,
        )
    )
    registry.register(
        ToolSpec(
            name="move_path",
            description="Move or rename a file or directory.",
            parameters=(
                ToolParameter("source", str, required=True, description="Existing source path"),
                ToolParameter("destination", str, required=True, description="New destination path"),
                ToolParameter("overwrite", bool, required=False, description="Allow overwrite", default=False),
            ),
            operation_type=FileOperation.MOVE,
            path_arg_name="source",
            handler=_tool_move_path,
        )
    )
    registry.register(
        ToolSpec(
            name="delete_file",
            description="Delete a single file (never deletes directories).",
            parameters=(
                ToolParameter("path", str, required=True, description="File path to delete"),
            ),
            operation_type=FileOperation.DELETE,
            path_arg_name="path",
            handler=_tool_delete_file,
        )
    )
    registry.register(
        ToolSpec(
            name="get_system_info",
            description="Retrieve basic local OS, Python, and approved directory info.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_get_system_info,
        )
    )
    registry.register(
        ToolSpec(
            name="get_datetime",
            description="Retrieve the current local and UTC date and time.",
            parameters=(),
            operation_type=FileOperation.NONE,
            path_arg_name=None,
            handler=_tool_get_datetime,
        )
    )

    from browser.tools import register_browser_tools

    register_browser_tools(registry, browser_engine=browser_engine)

    return registry
