"""Provider, model, and permission capability inspector for ZETRO."""

from __future__ import annotations

from dataclasses import dataclass

from core.router import AIRouter
from security.permissions import FileOperation, PermissionManager, PermissionMode
from tools.registry import ToolRegistry


@dataclass(frozen=True)
class ToolCapabilityEntry:
    """Inspection status for a single registered tool."""

    name: str
    operation_type: str
    exposed_to_provider: bool
    model_supported: bool
    permission_status: str
    reason: str = ""


@dataclass(frozen=True)
class CapabilityReport:
    """Complete snapshot of tool exposure, model support, and permission gating."""

    provider_name: str
    model_name: str
    permission_mode: str
    native_tool_calling: bool
    registered_tools: tuple[str, ...]
    exposed_tools: tuple[str, ...]
    model_supported_tools: tuple[str, ...]
    blocked_or_gated_tools: tuple[str, ...]
    entries: tuple[ToolCapabilityEntry, ...]

    def format_report(self) -> str:
        lines = [
            f"ACTIVE PROVIDER : {self.provider_name.upper()} ({self.model_name or 'unset'})",
            f"PERMISSION MODE : {self.permission_mode}",
            f"NATIVE TOOLS    : {'SUPPORTED' if self.native_tool_calling else 'UNSUPPORTED (JSON FALLBACK)'}",
            f"REGISTERED TOOLS: {len(self.registered_tools)}",
            f"EXPOSED TOOLS   : {len(self.exposed_tools)}",
            "-" * 52,
        ]
        for e in self.entries:
            reason_suffix = f" | {e.reason}" if e.reason else ""
            lines.append(
                f"- {e.name:18s} | exposed={e.exposed_to_provider} | "
                f"model={e.model_supported} | perm={e.permission_status}{reason_suffix}"
            )
        return "\n".join(lines)


def inspect_provider_capabilities(
    router: AIRouter,
    tool_registry: ToolRegistry,
    permission_manager: PermissionManager,
) -> CapabilityReport:
    """Inspect which tools are registered, exposed, model-supported, and permission-gated."""
    provider = router.get_provider()
    provider_name = router.active_mode if router.active_mode != "auto" else provider.name
    model_name = provider.model

    supports_fn = getattr(provider, "supports_tools", None)
    native_tools = bool(supports_fn()) if callable(supports_fn) else True

    specs = tool_registry.list_specs()
    registered = tuple(s.name for s in specs)
    exposed: list[str] = []
    model_supported: list[str] = []
    gated: list[str] = []
    entries: list[ToolCapabilityEntry] = []

    for spec in specs:
        exposed.append(spec.name)
        if native_tools:
            model_ok = True
            model_reason = ""
        else:
            model_ok = False
            model_reason = f"Model '{model_name}' lacks native tool calling; uses JSON fallback."

        if model_ok:
            model_supported.append(spec.name)

        if spec.operation_type == FileOperation.NONE:
            perm_status = "ALLOWED"
            perm_reason = ""
        elif permission_manager.mode == PermissionMode.FULL_CONTROL:
            perm_status = "ALLOWED (GLOBAL)"
            perm_reason = ""
        else:
            needs_app, reason = permission_manager.requires_approval(
                spec.operation_type,
                target_path=None,
                overwrite=(spec.operation_type == FileOperation.OVERWRITE),
            )
            if needs_app or spec.requires_approval:
                perm_status = "APPROVAL_REQUIRED"
                perm_reason = reason or "Requires user approval."
                gated.append(spec.name)
            else:
                perm_status = "AUTO_ALLOWED"
                perm_reason = ""

        combined_reason = " ".join(part for part in (model_reason, perm_reason) if part).strip()
        entries.append(
            ToolCapabilityEntry(
                name=spec.name,
                operation_type=spec.operation_type,
                exposed_to_provider=True,
                model_supported=model_ok,
                permission_status=perm_status,
                reason=combined_reason,
            )
        )

    return CapabilityReport(
        provider_name=provider_name,
        model_name=model_name,
        permission_mode=permission_manager.mode,
        native_tool_calling=native_tools,
        registered_tools=registered,
        exposed_tools=tuple(exposed),
        model_supported_tools=tuple(model_supported),
        blocked_or_gated_tools=tuple(gated),
        entries=tuple(entries),
    )
