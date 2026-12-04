"""Safe, permission-enforced built-in tools for ZETRO."""

from __future__ import annotations

from datetime import datetime, timezone
import fnmatch
import platform
import sys

from security.permissions import FileOperation, PermissionManager
from tools.registry import ToolParameter, ToolRegistry, ToolResult, ToolSpec

SUPPORTED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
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
    for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:150]:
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
    pattern: str,
    directory: str = ".",
) -> ToolResult:
    if not pattern.strip():
        return ToolResult(success=False, error="Search pattern cannot be empty.")
    target = permission_manager.validate_path(directory)
    if not target.is_dir():
        return ToolResult(success=False, error=f"Not a directory: {target}")

    matches: list[str] = []
    pat = pattern.strip()
    for item in target.rglob("*"):
        if item.is_symlink():
            continue
        if any(part in {".venv", ".git", "__pycache__"} for part in item.parts):
            continue
        if fnmatch.fnmatch(item.name.lower(), pat.lower()):
            matches.append(str(item))
            if len(matches) >= 100:
                break

    return ToolResult(
        success=True,
        output={"directory": str(target), "pattern": pat, "matches": matches},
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
    return ToolResult(
        success=True,
        output={"path": str(target), "bytes_written": len(content.encode("utf-8"))},
        files_changed=(str(target),),
    )


def _tool_get_system_info(permission_manager: PermissionManager) -> ToolResult:
    return ToolResult(
        success=True,
        output={
            "os": f"{platform.system()} {platform.release()}",
            "version": platform.version(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "approved_dirs": [str(d) for d in permission_manager.allowed_dirs],
        },
    )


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
            description="Search filenames matching a glob pattern in an approved directory.",
            parameters=(
                ToolParameter("pattern", str, required=True, description="Filename pattern e.g. *.py"),
                ToolParameter("directory", str, required=False, description="Root directory", default="."),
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
            description="Create a new text file (or overwrite if approved) in an approved location.",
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
