"""Modular AI planning and tool execution engine for ZETRO."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
import re
import threading
from typing import Any, Callable, Sequence

from core.router import AIRouter
from memory.manager import MemoryManager
from providers.base_provider import ChatMessage, ProviderError, ProviderResponse, ToolCall
from security.permissions import (
    PermissionErrorDetail,
    PermissionManager,
    resolve_windows_downloads_dir,
)
from tasks.manager import TaskManager
from tasks.models import TaskStatus
from tools.registry import ToolRegistry, ToolResult


@dataclass(frozen=True)
class ExecutionOutcome:
    """Result returned by TaskExecutor.execute()."""

    task_id: str
    status: str
    response: ProviderResponse | None = None
    error: str | None = None


class ApprovalCoordinator:
    """Thread-safe bridge allowing GUI approval buttons to unblock TaskExecutor."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiters: dict[int, tuple[threading.Event, list[bool]]] = {}

    def register(self, approval_id: int) -> threading.Event:
        with self._lock:
            evt = threading.Event()
            self._waiters[approval_id] = (evt, [])
            return evt

    def resolve(self, approval_id: int, approved: bool) -> None:
        with self._lock:
            entry = self._waiters.get(approval_id)
            if entry is not None:
                evt, result_box = entry
                result_box.append(approved)
                evt.set()

    def consume_decision(self, approval_id: int) -> bool | None:
        with self._lock:
            entry = self._waiters.pop(approval_id, None)
            if entry is None:
                return None
            _, result_box = entry
            return result_box[0] if result_box else None


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from raw model output (handling thinking tags and markdown fences)."""
    cleaned = raw_text.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx in range(len(cleaned) - 1, -1, -1):
        if cleaned[idx] != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


class TaskExecutor:
    """Executes actionable user requests via AI planning + validated local tools."""

    def __init__(
        self,
        router: AIRouter,
        task_manager: TaskManager,
        tool_registry: ToolRegistry,
        permission_manager: PermissionManager,
        memory_manager: MemoryManager | None = None,
        approval_coordinator: ApprovalCoordinator | None = None,
        max_steps: int = 5,
    ) -> None:
        self._router = router
        self._tasks = task_manager
        self._tools = tool_registry
        self._permissions = permission_manager
        self._memory = memory_manager
        self._approvals = approval_coordinator or ApprovalCoordinator()
        self._max_steps = max(1, min(max_steps, 10))
        self._logger = logging.getLogger("zetro.tasks.executor")

    @property
    def approval_coordinator(self) -> ApprovalCoordinator:
        return self._approvals

    def update_router(self, router: AIRouter) -> None:
        """Update the AIRouter used for planning calls."""
        self._router = router

    def _build_planner_system_prompt(self) -> str:
        tools_desc = self._tools.describe_for_prompt()
        downloads_dir = str(resolve_windows_downloads_dir())
        if self._permissions.is_global_scope:
            idx = self._permissions.get_filesystem_index()
            drives_str = ", ".join(f"{d.root} ({d.status})" for d in idx.drives)
            folders_str = ", ".join(f"{k}={v}" for k, v in idx.user_folders.items())
            scope_block = (
                "Permission Mode: FULL CONTROL — GLOBAL FILESYSTEM ACCESS\n"
                f"Discovered drives: {drives_str}\n"
                f"Current user folders: {folders_str}\n"
            )
            rule_5 = "5. Never request shell commands; operate within OS-accessible paths and avoid protected Windows system folders or secrets.\n"
        else:
            approved = ", ".join(str(d) for d in self._permissions.allowed_dirs)
            scope_block = f"Approved directories: {approved}\n"
            rule_5 = "5. Never request shell commands or paths outside approved directories.\n"

        provider = self._router.get_provider()
        no_think_hint = ""
        caps_fn = getattr(provider, "get_capabilities", None)
        if callable(caps_fn) and "thinking" in caps_fn():
            no_think_hint = "/no_think\n"

        return (
            f"{no_think_hint}"
            "You are ZETRO, a careful Windows 10 desktop AI agent.\n"
            f"{scope_block}"
            f"User Downloads directory: {downloads_dir}\n"
            "You have access ONLY to these safe registered tools:\n"
            f"{tools_desc}\n\n"
            "Rules:\n"
            "1. Respond ONLY with a single JSON object (no extra text).\n"
            "2. To call a tool, respond:\n"
            '   {"action": "tool_call", "tool": "<tool_name>", "args": {...}, "thought": "<short reason>"}\n'
            "3. When you have enough information to answer the user factually, respond:\n"
            '   {"action": "final_answer", "answer": "<your factual response>", "thought": "<short reason>"}\n'
            "4. Never invent tool outputs, file contents, or actions you did not perform.\n"
            f"{rule_5}"
            "6. If a tool fails due to permissions or missing parent directories, report that failure honestly in final_answer.\n"
        )

    def _call_provider(
        self,
        request_text: str,
        messages: Sequence[ChatMessage],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> ProviderResponse:
        decision = self._router.resolve_for_query(request_text)
        candidates = (decision.provider_key, *decision.fallback_order)
        last_err: ProviderError | None = None

        for idx, key in enumerate(candidates):
            provider = self._router.get_provider(key)
            try:
                if hasattr(provider, "generate_with_tools"):
                    raw = provider.generate_with_tools(messages, tools=tools)
                else:
                    raw = provider.generate(messages)
                reason = (
                    decision.reason
                    if idx == 0
                    else f"{decision.reason} -> Fallback to {key.upper()}"
                )
                return replace(raw, routing_reason=reason)
            except ProviderError as exc:
                last_err = exc
            except Exception as exc:
                last_err = ProviderError(
                    f"Provider '{key}' error ({type(exc).__name__})."
                )
        assert last_err is not None
        raise last_err

    def _requires_user_approval(
        self,
        tool_name: str,
        args: dict[str, Any],
    ) -> tuple[bool, str]:
        spec = self._tools.get(tool_name)
        if spec is None:
            return False, ""
        target_path = None
        overwrite = bool(args.get("overwrite", False))
        if "path" in args and isinstance(args["path"], str):
            try:
                target_path = self._permissions.validate_path(args["path"])
            except PermissionErrorDetail:
                # Let ToolRegistry.execute() handle and log the permission denial cleanly
                return False, ""

        needs = self._permissions.needs_approval(
            tool_requires_approval=spec.requires_approval,
            target_path=target_path,
            overwrite=overwrite,
        )
        detail = f"{tool_name}({json.dumps(args)})"
        return needs, detail

    def _run_validated_tool(
        self,
        *,
        task_id: str,
        step: int,
        tool_name: str,
        raw_args: dict[str, Any],
        last_provider: str,
        last_model: str,
        actions_performed: list[str],
        files_changed: list[str],
        warnings: list[str],
        cancel_evt: threading.Event,
        emit_update: Callable[[], None],
        on_approval_requested: Callable[[str], None] | None,
    ) -> str | ExecutionOutcome:
        """Central permission check, optional approval wait, policy revalidation, and tool execution."""
        perm_check = self._tools.check_permission(tool_name, raw_args, self._permissions)
        approved_for_step = False
        if perm_check.valid and perm_check.needs_approval:
            policy_ver_at_request = self._permissions.policy_version
            detail_payload = json.dumps(
                {
                    "tool": tool_name,
                    "operation": perm_check.operation,
                    "path": perm_check.target_path,
                    "exists": perm_check.exists,
                    "reason": perm_check.reason,
                }
            )
            approval = self._tasks.request_approval(task_id, tool_name, detail_payload)
            wait_evt = self._approvals.register(approval.id)
            emit_update()
            if on_approval_requested is not None:
                on_approval_requested(task_id)

            while not wait_evt.is_set():
                if cancel_evt.is_set():
                    self._tasks.resolve_approval(approval.id, False)
                    self._tasks.cancel_task(task_id, actions_performed=actions_performed)
                    emit_update()
                    return ExecutionOutcome(task_id=task_id, status=TaskStatus.CANCELLED)
                wait_evt.wait(0.15)

            approved = self._approvals.consume_decision(approval.id)
            if not approved or self._permissions.policy_version != policy_ver_at_request:
                if approved and self._permissions.policy_version != policy_ver_at_request:
                    self._tasks.add_step_event(
                        task_id,
                        "Authorization revoked because permission settings changed.",
                    )
                self._tasks.cancel_task(task_id, actions_performed=actions_performed)
                emit_update()
                return ExecutionOutcome(task_id=task_id, status=TaskStatus.CANCELLED)
            approved_for_step = True

        progress = int((step / float(self._max_steps)) * 90)
        self._tasks.transition(
            task_id,
            TaskStatus.RUNNING,
            activity=f"Step {step}: executing {tool_name}",
            progress_percent=progress,
            provider=last_provider,
            model=last_model,
            event_message=f"Executing tool '{tool_name}'",
        )
        emit_update()

        result: ToolResult = self._tools.execute(
            tool_name,
            raw_args,
            self._permissions,
            approved=approved_for_step,
        )
        if result.success:
            actions_performed.append(f"Executed {tool_name}({json.dumps(raw_args)})")
            for f in result.files_changed:
                if f not in files_changed:
                    files_changed.append(f)
            self._tasks.add_step_event(task_id, f"Tool '{tool_name}' succeeded")
            observation = json.dumps({"success": True, "output": result.output})
        else:
            err_msg = result.error or "Unknown tool error"
            warnings.append(f"Tool '{tool_name}' failed: {err_msg}")
            self._tasks.add_step_event(task_id, f"Tool '{tool_name}' failed: {err_msg}")
            observation = json.dumps({"success": False, "error": err_msg})

        emit_update()
        return observation

    def execute(
        self,
        task_id: str,
        request_text: str,
        cancel_event: threading.Event | None = None,
        on_update: Callable[[str], None] | None = None,
        on_approval_requested: Callable[[str], None] | None = None,
    ) -> ExecutionOutcome:
        """Run multi-step planning and tool execution for `task_id`."""
        cancel_evt = cancel_event or threading.Event()
        actions_performed: list[str] = []
        files_changed: list[str] = []
        warnings: list[str] = []

        def emit_update() -> None:
            if on_update is not None:
                on_update(task_id)

        if cancel_evt.is_set():
            self._tasks.cancel_task(task_id, actions_performed=actions_performed)
            emit_update()
            return ExecutionOutcome(task_id=task_id, status=TaskStatus.CANCELLED)

        self._tasks.transition(
            task_id,
            TaskStatus.PLANNING,
            activity="Planning task steps",
            progress_percent=None,
            event_message="Started AI task planning",
        )
        emit_update()

        scratchpad: list[ChatMessage] = [
            ChatMessage(role="system", content=self._build_planner_system_prompt()),
            ChatMessage(role="user", content=request_text),
        ]

        last_provider = self._router.active_mode
        last_model = self._router.get_provider().model
        last_reason = ""

        tool_schemas = self._tools.to_json_schemas()

        for step in range(1, self._max_steps + 1):
            if cancel_evt.is_set():
                self._tasks.cancel_task(task_id, actions_performed=actions_performed)
                emit_update()
                return ExecutionOutcome(task_id=task_id, status=TaskStatus.CANCELLED)

            try:
                ai_resp = self._call_provider(request_text, scratchpad, tools=tool_schemas)
                last_provider = ai_resp.provider
                last_model = ai_resp.model
                last_reason = ai_resp.routing_reason
            except ProviderError as exc:
                self._tasks.fail_task(
                    task_id,
                    error_text=str(exc),
                    provider=last_provider,
                    model=last_model,
                    actions_performed=actions_performed,
                )
                emit_update()
                return ExecutionOutcome(task_id=task_id, status=TaskStatus.FAILED, error=str(exc))

            # Path A: Provider returned native structured tool_calls (Ollama tools / Gemini function_calls)
            if ai_resp.tool_calls:
                scratchpad.append(
                    ChatMessage(
                        role="assistant",
                        content=ai_resp.content,
                        tool_calls=ai_resp.tool_calls,
                    )
                )
                for tc in ai_resp.tool_calls:
                    if cancel_evt.is_set():
                        self._tasks.cancel_task(task_id, actions_performed=actions_performed)
                        emit_update()
                        return ExecutionOutcome(task_id=task_id, status=TaskStatus.CANCELLED)

                    outcome_or_obs = self._run_validated_tool(
                        task_id=task_id,
                        step=step,
                        tool_name=tc.name,
                        raw_args=tc.arguments,
                        last_provider=last_provider,
                        last_model=last_model,
                        actions_performed=actions_performed,
                        files_changed=files_changed,
                        warnings=warnings,
                        cancel_evt=cancel_evt,
                        emit_update=emit_update,
                        on_approval_requested=on_approval_requested,
                    )
                    if isinstance(outcome_or_obs, ExecutionOutcome):
                        return outcome_or_obs

                    scratchpad.append(
                        ChatMessage(
                            role="tool",
                            content=outcome_or_obs,
                            tool_name=tc.name,
                            tool_call_id=tc.id,
                        )
                    )
                continue

            # Path B: JSON-structured planning fallback (or direct text answer)
            parsed = _extract_json_object(ai_resp.content)
            if parsed is None:
                if not actions_performed and warnings:
                    err_summary = "; ".join(warnings)
                    self._tasks.fail_task(
                        task_id,
                        error_text=err_summary,
                        provider=last_provider,
                        model=last_model,
                        actions_performed=actions_performed,
                    )
                    emit_update()
                    return ExecutionOutcome(
                        task_id=task_id,
                        status=TaskStatus.FAILED,
                        response=ProviderResponse(
                            content=ai_resp.content,
                            model=last_model,
                            provider=last_provider,
                            routing_reason=last_reason,
                        ),
                        error=err_summary,
                    )
                if not ai_resp.supports_native_tools and not actions_performed:
                    err_msg = (
                        f"Model '{last_model}' ({last_provider}) does not support native tool calling "
                        "and did not return a valid structured JSON tool plan. "
                        "Switch to a tool-capable model (e.g., qwen3:4b or gemini)."
                    )
                    self._tasks.fail_task(
                        task_id,
                        error_text=err_msg,
                        provider=last_provider,
                        model=last_model,
                        actions_performed=actions_performed,
                    )
                    emit_update()
                    return ExecutionOutcome(task_id=task_id, status=TaskStatus.FAILED, error=err_msg)

                actions_performed.append(
                    f"Generated direct response via {last_provider} ({last_model})"
                )
                return self._finalize_success(
                    task_id=task_id,
                    request_text=request_text,
                    answer=ai_resp.content,
                    provider=last_provider,
                    model=last_model,
                    routing_reason=last_reason,
                    actions_performed=actions_performed,
                    files_changed=files_changed,
                    warnings=warnings,
                    emit_update=emit_update,
                )

            action = str(parsed.get("action", "")).strip().lower()
            if not action and "tool" in parsed:
                action = "tool_call"

            if action == "final_answer":
                answer = str(parsed.get("answer", "")).strip() or ai_resp.content
                if not actions_performed and warnings:
                    err_summary = "; ".join(warnings)
                    self._tasks.fail_task(
                        task_id,
                        error_text=err_summary,
                        provider=last_provider,
                        model=last_model,
                        actions_performed=actions_performed,
                    )
                    emit_update()
                    return ExecutionOutcome(
                        task_id=task_id,
                        status=TaskStatus.FAILED,
                        response=ProviderResponse(
                            content=answer,
                            model=last_model,
                            provider=last_provider,
                            routing_reason=last_reason,
                        ),
                        error=err_summary,
                    )
                return self._finalize_success(
                    task_id=task_id,
                    request_text=request_text,
                    answer=answer,
                    provider=last_provider,
                    model=last_model,
                    routing_reason=last_reason,
                    actions_performed=actions_performed,
                    files_changed=files_changed,
                    warnings=warnings,
                    emit_update=emit_update,
                )

            if action != "tool_call":
                err = f"Planner returned unsupported action '{action}'."
                warnings.append(err)
                self._tasks.add_step_event(task_id, err)
                emit_update()
                break

            tool_name = str(parsed.get("tool", "")).strip()
            raw_args = parsed.get("args") or parsed.get("arguments") or parsed.get("parameters") or {}
            if not isinstance(raw_args, dict):
                raw_args = {}
            if not raw_args:
                raw_args = {
                    k: v
                    for k, v in parsed.items()
                    if k not in {"action", "tool", "args", "arguments", "parameters", "thought"}
                }

            outcome_or_obs = self._run_validated_tool(
                task_id=task_id,
                step=step,
                tool_name=tool_name,
                raw_args=raw_args,
                last_provider=last_provider,
                last_model=last_model,
                actions_performed=actions_performed,
                files_changed=files_changed,
                warnings=warnings,
                cancel_evt=cancel_evt,
                emit_update=emit_update,
                on_approval_requested=on_approval_requested,
            )
            if isinstance(outcome_or_obs, ExecutionOutcome):
                return outcome_or_obs

            scratchpad.append(ChatMessage(role="assistant", content=ai_resp.content))
            scratchpad.append(
                ChatMessage(
                    role="user",
                    content=(
                        f"Tool observation for '{tool_name}': {outcome_or_obs}\n"
                        "Decide the next step or return final_answer JSON."
                    ),
                )
            )

        # Fallback if step limit reached or loop exited without final_answer
        if not actions_performed and warnings:
            err_summary = "; ".join(warnings)
            self._tasks.fail_task(
                task_id,
                error_text=err_summary,
                provider=last_provider,
                model=last_model,
                actions_performed=actions_performed,
            )
            emit_update()
            return ExecutionOutcome(task_id=task_id, status=TaskStatus.FAILED, error=err_summary)

        warnings.append(f"Reached maximum step limit ({self._max_steps}).")
        summary = (
            "Completed available tool steps:\n" + "\n".join(f"- {a}" for a in actions_performed)
            if actions_performed
            else "No tool actions succeeded within step limit."
        )
        return self._finalize_success(
            task_id=task_id,
            request_text=request_text,
            answer=summary,
            provider=last_provider,
            model=last_model,
            routing_reason=last_reason,
            actions_performed=actions_performed,
            files_changed=files_changed,
            warnings=warnings,
            emit_update=emit_update,
        )

    def _finalize_success(
        self,
        task_id: str,
        request_text: str,
        answer: str,
        provider: str,
        model: str,
        routing_reason: str,
        actions_performed: Sequence[str],
        files_changed: Sequence[str],
        warnings: Sequence[str],
        emit_update: Callable[[], None],
    ) -> ExecutionOutcome:
        if self._memory is not None:
            try:
                self._memory.log_turn("user", request_text, provider=provider, model=model)
                self._memory.log_turn("assistant", answer, provider=provider, model=model)
            except Exception:
                pass

        self._tasks.complete_task(
            task_id,
            result_text=answer,
            provider=provider,
            model=model,
            actions_performed=actions_performed,
            files_changed=files_changed,
            warnings=warnings,
        )
        emit_update()
        return ExecutionOutcome(
            task_id=task_id,
            status=TaskStatus.COMPLETED,
            response=ProviderResponse(
                content=answer,
                model=model,
                provider=provider,
                routing_reason=routing_reason,
            ),
        )
