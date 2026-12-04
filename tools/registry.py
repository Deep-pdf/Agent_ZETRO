"""Modular tool registry with schema validation, permissions, and structured output."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from security.permissions import PermissionErrorDetail, PermissionManager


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
class ToolSpec:
    """Metadata, schema, and handler for a registered ZETRO tool."""

    name: str
    description: str
    parameters: tuple[ToolParameter, ...] = ()
    requires_approval: bool = False
    handler: Callable[..., ToolResult] = field(repr=False, default=lambda **_kw: ToolResult(False, error="No handler"))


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

    def describe_for_prompt(self) -> str:
        """Format registered tool schemas concisely for AI planning prompts."""
        lines: list[str] = []
        for spec in self.list_specs():
            params_desc = ", ".join(
                f"{p.name}: {p.param_type.__name__}"
                f"{'' if p.required else f' (optional, default={p.default!r})'}"
                for p in spec.parameters
            )
            lines.append(f"- {spec.name}({params_desc}): {spec.description}")
        return "\n".join(lines)

    @staticmethod
    def validate_args(spec: ToolSpec, raw_args: dict[str, Any]) -> dict[str, Any]:
        """Validate and coerce arguments against `spec.parameters`."""
        if not isinstance(raw_args, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        allowed_names = {p.name for p in spec.parameters}
        unknown = set(raw_args.keys()) - allowed_names
        if unknown:
            raise ValueError(f"Unknown argument(s) for '{spec.name}': {', '.join(sorted(unknown))}")

        validated: dict[str, Any] = {}
        for param in spec.parameters:
            if param.name not in raw_args or raw_args[param.name] is None:
                if param.required:
                    raise ValueError(f"Missing required argument '{param.name}' for '{spec.name}'.")
                validated[param.name] = param.default
                continue

            val = raw_args[param.name]
            # Python bool is a subclass of int; guard explicitly
            if param.param_type is int and isinstance(val, bool):
                raise ValueError(f"Argument '{param.name}' must be an int, not bool.")
            if not isinstance(val, param.param_type):
                raise ValueError(
                    f"Argument '{param.name}' for '{spec.name}' must be {param.param_type.__name__}."
                )
            validated[param.name] = val

        return validated

    def execute(
        self,
        name: str,
        raw_args: dict[str, Any],
        permission_manager: PermissionManager,
    ) -> ToolResult:
        """Validate arguments, invoke the tool with permission checks, and audit-log."""
        spec = self.get(name)
        if spec is None:
            err = f"Unknown tool '{name}'."
            permission_manager.log_invocation(name, False, err)
            return ToolResult(success=False, error=err)

        try:
            args = self.validate_args(spec, raw_args)
            result = spec.handler(permission_manager=permission_manager, **args)
            permission_manager.log_invocation(
                name,
                result.success,
                result.error or "ok",
            )
            return result
        except PermissionErrorDetail as exc:
            permission_manager.log_invocation(name, False, str(exc))
            return ToolResult(success=False, error=str(exc))
        except ValueError as exc:
            permission_manager.log_invocation(name, False, str(exc))
            return ToolResult(success=False, error=str(exc))
        except Exception as exc:
            err = f"Tool '{name}' failed ({type(exc).__name__}): {exc}"
            permission_manager.log_invocation(name, False, err)
            return ToolResult(success=False, error=err)
