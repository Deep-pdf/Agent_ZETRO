"""Modular tool registry with schema validation, permissions, and structured output."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from security.path_resolver import FilesystemContext, SmartPathResolver
from security.permissions import (
    FileOperation,
    PermissionErrorDetail,
    PermissionManager,
)


@dataclass(frozen=True)
class ToolParameter:
    """Schema definition for a single tool argument."""

    name: str
    param_type: type
    required: bool = True
    description: str = ""
    default: Any = None


@dataclass(frozen=True)
class ToolResult:
    """Structured output returned by any registered tool."""

    success: bool
    output: Any = None
    error: str | None = None
    files_changed: tuple[str, ...] = ()


@dataclass(frozen=True)
class PermissionCheckResult:
    """Outcome of pre-execution permission & path validation."""

    valid: bool
    needs_approval: bool
    reason: str = ""
    operation: str = FileOperation.NONE
    target_path: str = ""
    exists: bool = False
    error: str | None = None
    ambiguous: bool = False
    candidates: tuple[str, ...] = ()
    resolved_args: dict[str, Any] | None = None


@dataclass(frozen=True)
class ToolSpec:
    """Metadata, schema, and handler for a registered ZETRO tool."""

    name: str
    description: str
    parameters: tuple[ToolParameter, ...] = ()
    operation_type: str = FileOperation.NONE
    path_arg_name: str | None = "path"
    requires_approval: bool = False
    handler: Callable[..., ToolResult] = field(
        repr=False,
        default=lambda **_kw: ToolResult(False, error="No handler"),
    )


class ToolRegistry:
    """Central registry for safe, validated ZETRO tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register a ToolSpec by its unique name."""
        if not spec.name.strip():
            raise ValueError("Tool name cannot be empty.")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        """Return a registered ToolSpec by name, or None if missing."""
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        """Return all registered ToolSpec objects sorted by name."""
        return [self._tools[k] for k in sorted(self._tools.keys())]

    def describe_for_prompt(self, allowed_names: tuple[str, ...] | list[str] | None = None) -> str:
        """Format registered tool schemas concisely for AI planning prompts."""
        allowed_set = set(allowed_names) if allowed_names else None
        lines: list[str] = []
        for spec in self.list_specs():
            if allowed_set is not None and spec.name not in allowed_set:
                continue
            params_desc = ", ".join(
                f"{p.name}: {p.param_type.__name__}"
                f"{'' if p.required else f' (optional, default={p.default!r})'}"
                for p in spec.parameters
            )
            lines.append(f"- {spec.name}({params_desc}): {spec.description}")
        return "\n".join(lines)

    def to_json_schemas(
        self,
        allowed_names: tuple[str, ...] | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Export registered tools in standard OpenAI/Ollama JSON function-calling schema."""
        allowed_set = set(allowed_names) if allowed_names else None
        type_map = {str: "string", int: "integer", bool: "boolean", float: "number"}
        schemas: list[dict[str, Any]] = []
        for spec in self.list_specs():
            if allowed_set is not None and spec.name not in allowed_set:
                continue
            properties: dict[str, Any] = {}
            required: list[str] = []
            for p in spec.parameters:
                properties[p.name] = {
                    "type": type_map.get(p.param_type, "string"),
                    "description": p.description or p.name,
                }
                if p.required:
                    required.append(p.name)
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                            "required": required,
                        },
                    },
                }
            )
        return schemas

    @staticmethod
    def validate_args(spec: ToolSpec, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate and coerce arguments against `spec.parameters`."""
        if not isinstance(raw_args, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        allowed_names = {p.name for p in spec.parameters}
        unknown = set(raw_args.keys()) - allowed_names
        if unknown:
            raise ValueError(
                f"Unknown argument(s) for '{spec.name}': {', '.join(sorted(unknown))}"
            )

        validated: dict[str, Any] = {}
        for param in spec.parameters:
            if param.name not in raw_args or raw_args[param.name] is None:
                if param.required:
                    raise ValueError(
                        f"Missing required argument '{param.name}' for '{spec.name}'."
                    )
                validated[param.name] = param.default
                continue

            val = raw_args[param.name]
            if param.param_type is int and isinstance(val, bool):
                raise ValueError(f"Argument '{param.name}' must be an int, not bool.")
            if not isinstance(val, param.param_type):
                raise ValueError(
                    f"Argument '{param.name}' for '{spec.name}' must be {param.param_type.__name__}."
                )
            if param.required and param.param_type is str and not val.strip():
                raise ValueError(
                    f"Required argument '{param.name}' for '{spec.name}' cannot be empty."
                )
            validated[param.name] = val

        return validated

    def check_permission(
        self,
        name: str,
        raw_args: dict[str, Any],
        permission_manager: PermissionManager,
        path_resolver: SmartPathResolver | None = None,
        fs_context: FilesystemContext | None = None,
        hint_text: str = "",
    ) -> PermissionCheckResult:
        """Validate arguments, smart-resolve canonical paths, and check permission mode centrally."""
        spec = self.get(name)
        if spec is None:
            return PermissionCheckResult(
                valid=False,
                needs_approval=False,
                error=f"Unknown tool '{name}'.",
            )

        try:
            args = self.validate_args(spec, raw_args)
        except ValueError as exc:
            return PermissionCheckResult(valid=False, needs_approval=False, error=str(exc))

        resolved_args = dict(args)
        resolved_path: Path | None = None
        if spec.operation_type != FileOperation.NONE and spec.path_arg_name:
            raw_path = args.get(spec.path_arg_name)
            if isinstance(raw_path, str):
                _search_tools = {
                    "search_files",
                    "search_files_by_name",
                    "search_files_by_extension",
                    "search_files_by_content",
                }
                if spec.name in _search_tools and not raw_path.strip():
                    resolved_args[spec.path_arg_name] = ""
                elif spec.name in _search_tools and raw_path.strip() in {"*", "GLOBAL", "global"}:
                    if not permission_manager.is_global_scope:
                        return PermissionCheckResult(
                            valid=False,
                            needs_approval=False,
                            operation=spec.operation_type,
                            target_path=raw_path,
                            error="Global drive search requires FULL CONTROL mode.",
                        )
                    resolved_args[spec.path_arg_name] = "*"
                else:
                    expected_kind = (
                        "dir"
                        if spec.name in {"list_directory", "rename_directory", "move_directory"} | _search_tools
                        else (
                            "file"
                            if spec.name
                            in {
                                "read_file",
                                "get_file_metadata",
                                "edit_text_file",
                                "overwrite_file",
                                "append_file",
                                "delete_file",
                                "rename_file",
                                "move_file",
                                "copy_file",
                            }
                            else "any"
                        )
                    )
                    ctx_hit = (
                        fs_context.resolve_reference(raw_path, expected_kind, permission_manager)
                        if fs_context is not None
                        else None
                    )
                    if ctx_hit is not None:
                        resolved_path = ctx_hit
                        resolved_args[spec.path_arg_name] = str(resolved_path)
                    elif path_resolver is not None:
                        if spec.name in {"create_directory", "create_text_file"}:
                            res = path_resolver.resolve_parent_for_creation(raw_path)
                        else:
                            res = path_resolver.resolve_existing(
                                raw_path,
                                expected_kind=expected_kind,
                                hint_text=hint_text,
                            )
                        if res.status == "ambiguous":
                            return PermissionCheckResult(
                                valid=False,
                                needs_approval=False,
                                operation=spec.operation_type,
                                target_path=raw_path,
                                error=res.reason,
                                ambiguous=True,
                                candidates=tuple(str(c.path) for c in res.candidates),
                                resolved_args=resolved_args,
                            )
                        if res.status in {"blocked", "not_found"} or res.resolved_path is None:
                            return PermissionCheckResult(
                                valid=False,
                                needs_approval=False,
                                operation=spec.operation_type,
                                target_path=raw_path,
                                error=res.reason or f"Path not found: '{raw_path}'.",
                            )
                        resolved_path = res.resolved_path
                        resolved_args[spec.path_arg_name] = str(resolved_path)
                    else:
                        try:
                            resolved_path = permission_manager.validate_path(raw_path)
                        except PermissionErrorDetail as exc:
                            return PermissionCheckResult(
                                valid=False,
                                needs_approval=False,
                                operation=spec.operation_type,
                                target_path=raw_path,
                                error=str(exc),
                            )

            if spec.name in {"move_file", "move_directory", "copy_file"} and isinstance(
                args.get("destination_directory"), str
            ):
                dst_dir_raw = args["destination_directory"]
                if path_resolver is not None:
                    dst_res = path_resolver.resolve_existing(dst_dir_raw, expected_kind="dir", hint_text=hint_text)
                    if dst_res.status in {"blocked", "not_found", "ambiguous"} or dst_res.resolved_path is None:
                        return PermissionCheckResult(
                            valid=False,
                            needs_approval=False,
                            operation=spec.operation_type,
                            target_path=dst_dir_raw,
                            error=dst_res.reason,
                            ambiguous=(dst_res.status == "ambiguous"),
                            candidates=tuple(str(c.path) for c in dst_res.candidates),
                        )
                    resolved_args["destination_directory"] = str(dst_res.resolved_path)
                else:
                    try:
                        permission_manager.validate_path(dst_dir_raw)
                    except PermissionErrorDetail as exc:
                        return PermissionCheckResult(
                            valid=False,
                            needs_approval=False,
                            operation=spec.operation_type,
                            target_path=dst_dir_raw,
                            error=str(exc),
                        )

            if spec.name == "move_path" and isinstance(args.get("destination"), str):
                dst_raw = args["destination"]
                if path_resolver is not None:
                    dst_res = path_resolver.resolve_parent_for_creation(dst_raw)
                    if dst_res.status in {"blocked", "not_found", "ambiguous"} or dst_res.resolved_path is None:
                        return PermissionCheckResult(
                            valid=False,
                            needs_approval=False,
                            operation=spec.operation_type,
                            target_path=dst_raw,
                            error=dst_res.reason,
                            ambiguous=(dst_res.status == "ambiguous"),
                            candidates=tuple(str(c.path) for c in dst_res.candidates),
                        )
                    resolved_args["destination"] = str(dst_res.resolved_path)
                else:
                    try:
                        permission_manager.validate_path(dst_raw)
                    except PermissionErrorDetail as exc:
                        return PermissionCheckResult(
                            valid=False,
                            needs_approval=False,
                            operation=spec.operation_type,
                            target_path=dst_raw,
                            error=str(exc),
                        )

        exists = resolved_path.exists() if resolved_path is not None else False
        overwrite = bool(args.get("overwrite", False))
        needs_app, reason = permission_manager.requires_approval(
            operation=spec.operation_type,
            target_path=resolved_path,
            overwrite=overwrite,
        )
        if spec.requires_approval and not needs_app:
            needs_app = True
            reason = f"Tool '{spec.name}' requires explicit confirmation."

        return PermissionCheckResult(
            valid=True,
            needs_approval=needs_app,
            reason=reason,
            operation=spec.operation_type,
            target_path=str(resolved_path) if resolved_path is not None else "",
            exists=exists,
            resolved_args=resolved_args,
        )

    def execute(
        self,
        name: str,
        raw_args: dict[str, Any],
        permission_manager: PermissionManager,
        approved: bool = False,
        path_resolver: SmartPathResolver | None = None,
        fs_context: FilesystemContext | None = None,
        hint_text: str = "",
    ) -> ToolResult:
        """Validate arguments, enforce permissions, invoke handler, and audit-log."""
        spec = self.get(name)
        if spec is None:
            err = f"Unknown tool '{name}'."
            permission_manager.log_invocation(name, False, err)
            return ToolResult(success=False, error=err)

        check = self.check_permission(
            name,
            raw_args,
            permission_manager,
            path_resolver=path_resolver,
            fs_context=fs_context,
            hint_text=hint_text,
        )
        if not check.valid:
            permission_manager.log_invocation(
                name,
                False,
                check.error or "Validation failed",
                path=check.target_path,
            )
            return ToolResult(success=False, error=check.error)

        if check.needs_approval and not approved:
            err = f"Approval required for '{name}': {check.reason}"
            permission_manager.record_activity(
                check.operation,
                check.target_path or "-",
                "DENIED_NO_APPROVAL",
                err,
            )
            return ToolResult(success=False, error=err)

        try:
            args = check.resolved_args if check.resolved_args is not None else self.validate_args(spec, raw_args)
            result = spec.handler(permission_manager=permission_manager, **args)
            if result.success and (
                result.files_changed
                or spec.operation_type
                in {
                    FileOperation.CREATE_DIR,
                    FileOperation.CREATE_FILE,
                    FileOperation.MODIFY,
                    FileOperation.OVERWRITE,
                    FileOperation.MOVE,
                    FileOperation.DELETE,
                }
            ):
                from tools.search_service import invalidate_search_cache

                invalidate_search_cache()
            permission_manager.log_invocation(
                name,
                result.success,
                result.error or "ok",
                path=check.target_path,
            )
            return result
        except PermissionErrorDetail as exc:
            permission_manager.log_invocation(name, False, str(exc), path=check.target_path)
            return ToolResult(success=False, error=str(exc))
        except ValueError as exc:
            permission_manager.log_invocation(name, False, str(exc), path=check.target_path)
            return ToolResult(success=False, error=str(exc))
        except Exception as exc:
            err = f"Tool '{name}' failed ({type(exc).__name__}): {exc}"
            permission_manager.log_invocation(name, False, err, path=check.target_path)
            return ToolResult(success=False, error=err)
