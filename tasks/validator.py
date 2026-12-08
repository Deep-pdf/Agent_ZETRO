"""Pre-execution plan validation and safety gates for ZETRO TaskPlanner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from security.permissions import PermissionErrorDetail, PermissionManager
from tasks.intent import FilesystemIntent, validate_tool_for_intent
from tasks.models import PlanStep, TaskPlan
from tools.registry import ToolRegistry

# Internal non-filesystem synthesis steps allowed in a TaskPlan
INTERNAL_PLAN_TOOLS: frozenset[str] = frozenset({"llm_summarize", "final_report"})

# Canonical operation -> primary tool mapping
OPERATION_PRIMARY_TOOL: dict[str, str] = {
    FilesystemIntent.MOVE_FILE: "move_file",
    FilesystemIntent.MOVE_DIRECTORY: "move_directory",
    FilesystemIntent.COPY_FILE: "copy_file",
    FilesystemIntent.RENAME_FILE: "rename_file",
    FilesystemIntent.RENAME_DIRECTORY: "rename_directory",
    FilesystemIntent.EDIT_TEXT_REPLACE: "edit_text_file",
    FilesystemIntent.OVERWRITE_FILE: "overwrite_file",
    FilesystemIntent.APPEND_FILE: "append_file",
    FilesystemIntent.CREATE_FILE: "create_text_file",
    FilesystemIntent.CREATE_DIRECTORY: "create_directory",
    FilesystemIntent.DELETE_FILE: "delete_file",
    FilesystemIntent.SEARCH_FILES: "search_files_by_name",
    FilesystemIntent.READ_FILE: "read_file",
    FilesystemIntent.LIST_DIRECTORY: "list_directory",
}

_FORBIDDEN_TOOLS: frozenset[str] = frozenset(
    {
        "run_shell",
        "shell",
        "bash",
        "powershell",
        "cmd",
        "exec_python",
        "python_exec",
        "eval",
        "subprocess",
    }
)

_PLACEHOLDER_RE = re.compile(r"\{\{step_(\d+)\.([a-zA-Z0-9_]+)\}\}")


@dataclass(frozen=True)
class PlanValidationResult:
    """Outcome of validating a TaskPlan before execution."""

    valid: bool
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    requires_bulk_preview: bool = False
    bulk_preview_items: tuple[str, ...] = ()


class PlanValidator:
    """Validates every step of a TaskPlan against ToolRegistry, Intent, and Permissions."""

    def __init__(
        self,
        tool_registry: ToolRegistry,
        permission_manager: PermissionManager,
    ) -> None:
        self._tools = tool_registry
        self._permissions = permission_manager

    @staticmethod
    def _contains_placeholder(val: Any) -> bool:
        return isinstance(val, str) and bool(_PLACEHOLDER_RE.search(val))

    def _validate_step_args(self, step: PlanStep) -> list[str]:
        errors: list[str] = []
        if step.tool_name in INTERNAL_PLAN_TOOLS:
            return errors

        spec = self._tools.get(step.tool_name)
        if spec is None:
            return [f"Step {step.step_id}: unknown tool '{step.tool_name}'."]

        # Check unknown or missing required args while allowing {{step_N.field}} placeholders
        allowed = {p.name for p in spec.parameters}
        unknown = set(step.arguments.keys()) - allowed
        if unknown:
            errors.append(
                f"Step {step.step_id}: unknown argument(s) for '{step.tool_name}': {', '.join(sorted(unknown))}."
            )

        for param in spec.parameters:
            val = step.arguments.get(param.name)
            if val is None:
                if param.required:
                    errors.append(
                        f"Step {step.step_id}: missing required argument '{param.name}' for '{step.tool_name}'."
                    )
                continue
            if self._contains_placeholder(val):
                # Ensure referenced step precedes this step
                for m in _PLACEHOLDER_RE.finditer(str(val)):
                    ref_id = int(m.group(1))
                    if ref_id >= step.step_id or ref_id < 1:
                        errors.append(
                            f"Step {step.step_id}: placeholder references invalid step {ref_id}."
                        )
                continue
            if param.param_type is int and isinstance(val, bool):
                errors.append(f"Step {step.step_id}: argument '{param.name}' must be int.")
            elif not isinstance(val, param.param_type):
                errors.append(
                    f"Step {step.step_id}: argument '{param.name}' must be {param.param_type.__name__}."
                )
        return errors

    def _check_request_consistency(self, plan: TaskPlan) -> list[str]:
        """Ensure destructive steps are never injected when not requested."""
        errors: list[str] = []
        low_req = plan.original_request.lower()
        delete_requested = bool(re.search(r"\b(delete|remove|erase|purge)\b", low_req))
        for step in plan.steps:
            if step.tool_name in _FORBIDDEN_TOOLS:
                errors.append(
                    f"Step {step.step_id}: forbidden tool '{step.tool_name}' (shell/arbitrary execution prohibited)."
                )
            if step.tool_name == "delete_file" and not delete_requested:
                errors.append(
                    f"Step {step.step_id}: 'delete_file' is inconsistent with original request (no deletion requested)."
                )
        return errors

    def validate_plan(
        self,
        plan: TaskPlan,
        require_bulk_approval: bool = True,
    ) -> PlanValidationResult:
        """Validate an entire TaskPlan before execution begins."""
        errors: list[str] = []
        warnings: list[str] = []
        seen_ids: set[int] = set()

        errors.extend(self._check_request_consistency(plan))

        mutating_steps = 0
        preview_items: list[str] = []

        for step in plan.steps:
            # 1. Dependency ordering
            for dep in step.dependencies:
                if dep not in seen_ids:
                    errors.append(
                        f"Step {step.step_id}: dependency step {dep} is missing or out of order."
                    )
            seen_ids.add(step.step_id)

            # 2. Tool existence & operation-type compatibility
            if step.tool_name not in INTERNAL_PLAN_TOOLS:
                if self._tools.get(step.tool_name) is None:
                    errors.append(f"Step {step.step_id}: tool '{step.tool_name}' is not registered.")
                    continue
                ok_intent, intent_err = validate_tool_for_intent(step.operation_type, step.tool_name)
                if not ok_intent:
                    errors.append(f"Step {step.step_id}: {intent_err}")

            # 3. Argument schema & placeholder validation
            errors.extend(self._validate_step_args(step))

            # 4. Concrete path & permission boundary check when paths are already concrete
            if step.tool_name not in INTERNAL_PLAN_TOOLS:
                spec = self._tools.get(step.tool_name)
                if spec is not None and spec.path_arg_name:
                    raw_path = step.arguments.get(spec.path_arg_name)
                    if isinstance(raw_path, str) and raw_path.strip() and not self._contains_placeholder(raw_path):
                        # Validate permission boundary if path is absolute
                        p = Path(raw_path).expanduser()
                        if p.is_absolute():
                            try:
                                self._permissions.validate_path(str(p))
                            except PermissionErrorDetail as exc:
                                errors.append(f"Step {step.step_id}: {exc}")

            if step.tool_name in {
                "move_file",
                "move_directory",
                "copy_file",
                "delete_file",
                "overwrite_file",
                "rename_file",
                "rename_directory",
            }:
                mutating_steps += 1
                preview_items.append(f"Step {step.step_id}: {step.tool_name} -> {step.title}")

        requires_bulk = require_bulk_approval and mutating_steps >= 3
        return PlanValidationResult(
            valid=len(errors) == 0,
            errors=tuple(errors),
            warnings=tuple(warnings),
            requires_bulk_preview=requires_bulk,
            bulk_preview_items=tuple(preview_items),
        )

