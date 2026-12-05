"""Safe, permission-enforced built-in tools for ZETRO."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import platform
import shutil
import sys

from security.permissions import FileOperation, PermissionManager
from tools.registry import ToolParameter, ToolRegistry, ToolResult, ToolSpec
from tools.search_service import SEARCHABLE_TEXT_EXTENSIONS, search_filesystem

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
            "directories_scanned": summary.directories_scanned,
            "files_scanned": summary.files_scanned,
            "inaccessible_skipped": summary.inaccessible_skipped,
            "truncated": summary.truncated,
            "roots_searched": list(summary.roots_searched),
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
    target_text: str = "",
    replacement_text: str = "",
    new_content: str = "",
) -> ToolResult:
    target = permission_manager.validate_path(path)
    if not target.is_file():
        return ToolResult(success=False, error=f"File not found (will not create a new file): {target}")
    suffix = target.suffix.lower()
    if suffix and suffix not in SUPPORTED_TEXT_EXTENSIONS:
        return ToolResult(success=False, error=f"Unsupported file extension '{suffix}'.")

    original = target.read_text(encoding="utf-8")
    if new_content:
        updated = new_content
    elif not target_text and replacement_text:
        updated = replacement_text
    elif target_text:
        if target_text not in original:
            return ToolResult(success=False, error=f"Target text not found in '{target}'.")
        updated = original.replace(target_text, replacement_text, 1)
    else:
        return ToolResult(
            success=False,
            error="Provide either 'new_content' or ('target_text' and 'replacement_text').",
        )

    target.write_text(updated, encoding="utf-8")
    verified = target.read_text(encoding="utf-8")
    if verified != updated:
        return ToolResult(success=False, error=f"Edit verification failed for '{target}'.")
    return ToolResult(
        success=True,
        output={"path": str(target), "edited": True, "verified_content": verified},
        files_changed=(str(target),),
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


def create_default_registry() -> ToolRegistry:
    """Build and return a ToolRegistry populated with ZETRO's safe Phase 8 tools."""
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
            description=(
                "Edit an existing supported text file. Provide 'new_content' to replace the whole file, "
                "or 'target_text' + 'replacement_text' for a targeted replacement."
            ),
            parameters=(
                ToolParameter("path", str, required=True, description="Target file path"),
                ToolParameter("target_text", str, required=False, description="Exact existing text to replace", default=""),
                ToolParameter("replacement_text", str, required=False, description="Replacement text", default=""),
                ToolParameter("new_content", str, required=False, description="Full new content for the file", default=""),
            ),
            operation_type=FileOperation.MODIFY,
            path_arg_name="path",
            handler=_tool_edit_text_file,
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

    return registry
