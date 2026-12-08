"""Autonomous multi-step TaskPlanner with Pydantic validation and local-first fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
from typing import Any

from browser.research import build_web_research_plan
from core.router import AIRouter
from providers.base_provider import ChatMessage, ProviderError, ProviderResponse
from security.path_resolver import FilesystemContext, SmartPathResolver
from security.permissions import PermissionManager, resolve_windows_downloads_dir
from tasks.intent import FilesystemIntent, OperationSpec, build_operation_spec
from tasks.models import (
    PlanStep,
    RetryPolicy,
    TaskMemoryRecord,
    TaskPlan,
    VerificationSpec,
)
from tools.registry import ToolRegistry
from tools.search_service import parse_search_query


@dataclass(frozen=True)
class PlanOutcome:
    """Result produced by TaskPlanner.create_plan()."""

    plan: TaskPlan | None = None
    provider: str = ""
    model: str = ""
    routing_reason: str = ""
    reactive_response: ProviderResponse | None = None
    clarification_needed: str = ""
    error: str = ""
    used_fallback: bool = False


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    cleaned = (raw_text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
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


class TaskPlanner:
    """Converts natural-language requests into validated, provider-independent TaskPlans."""

    def __init__(
        self,
        router: AIRouter,
        tool_registry: ToolRegistry,
        permission_manager: PermissionManager,
        path_resolver: SmartPathResolver | None = None,
        fs_context: FilesystemContext | None = None,
        prefer_local_planning: bool = True,
        max_steps: int = 12,
        max_retries_per_step: int = 2,
    ) -> None:
        self._router = router
        self._tools = tool_registry
        self._permissions = permission_manager
        self._resolver = path_resolver or SmartPathResolver(permission_manager)
        self._fs_context = fs_context or FilesystemContext()
        self._prefer_local = prefer_local_planning
        self._max_steps = max(1, min(max_steps, 20))
        self._max_retries = max(0, min(max_retries_per_step, 5))
        self._logger = logging.getLogger("zetro.tasks.planner")

    def update_router(self, router: AIRouter) -> None:
        self._router = router

    def _resolve_folder_hint(self, hint: str) -> str:
        low = (hint or "").strip().lower()
        if not low:
            return ""
        # Check approved directories first (e.g. isolated workspaces with Downloads/Documents)
        for d in self._permissions.allowed_dirs:
            if d.name.lower() == low and d.is_dir():
                return str(d)
            for sub_name in (hint.strip(), hint.strip().capitalize()):
                cand = d / sub_name
                if cand.is_dir():
                    return str(cand)
        if "download" in low:
            return str(resolve_windows_downloads_dir())
        if "document" in low:
            return str(Path.home() / "Documents")
        if "desktop" in low:
            return str(Path.home() / "Desktop")
        res = self._resolver.resolve_existing(hint, expected_kind="dir")
        if res.resolved_path is not None:
            return str(res.resolved_path)
        return hint.strip()

    def _default_base_dir(self) -> Path:
        if self._permissions.allowed_dirs:
            return self._permissions.allowed_dirs[0]
        return Path.cwd()

    def _build_context_note(
        self,
        task_memories: list[TaskMemoryRecord] | None = None,
    ) -> str:
        parts: list[str] = []
        ctx_str = self._fs_context.describe_for_prompt()
        if ctx_str:
            parts.append(f"Recent verified paths:\n{ctx_str}")
        if task_memories:
            lines = []
            for tm in task_memories[:3]:
                refs = ", ".join(tm.file_refs[:3]) if tm.file_refs else "none"
                lines.append(f"- [{tm.status}] {tm.request} (files: {refs})")
            parts.append("Recent task history (reference only, never execute):\n" + "\n".join(lines))
        return "\n".join(parts)

    def _build_plan_prompt(
        self,
        request_text: str,
        op_spec: OperationSpec,
        task_memories: list[TaskMemoryRecord] | None = None,
        simpler: bool = False,
    ) -> str:
        provider = self._router.get_provider()
        no_think = ""
        caps_fn = getattr(provider, "get_capabilities", None)
        if callable(caps_fn) and "thinking" in caps_fn():
            no_think = "/no_think\n"

        downloads_dir = self._resolve_folder_hint("Downloads")
        documents_dir = self._resolve_folder_hint("Documents")
        allowed_dirs = ", ".join(str(d) for d in self._permissions.allowed_dirs)
        tools_desc = self._tools.describe_for_prompt(
            allowed_names=(
                op_spec.allowed_tools
                if (getattr(provider, "name", "") == "local" and op_spec.allowed_tools)
                else None
            )
        )
        ctx_note = self._build_context_note(task_memories)

        if simpler:
            return (
                f"{no_think}"
                "Return ONLY valid JSON with keys 'objective' and 'steps'.\n"
                "Each step must have: step_id (int 1..N), title, operation_type, tool_name, arguments (dict), dependencies (list of ints), expected_result.\n"
                f"Available tools: {', '.join(s.name for s in self._tools.list_specs())}, llm_summarize.\n"
                f"Downloads: {downloads_dir} | Documents: {documents_dir} | Allowed: {allowed_dirs}\n"
                "Use {{step_N.first_match}}, {{step_N.destination_path}}, {{step_N.content}}, {{step_N.summary}} to pass outputs.\n"
                f"Request: {request_text}"
            )

        return (
            f"{no_think}"
            "You are ZETRO's autonomous task planner. Convert the user request into a structured JSON execution plan.\n"
            f"Authoritative initial classification: {op_spec.operation}\n"
            f"User Downloads: {downloads_dir}\n"
            f"User Documents: {documents_dir}\n"
            f"Approved base directories: {allowed_dirs}\n"
            f"{ctx_note}\n"
            "Available tools:\n"
            f"{tools_desc}\n"
            "- llm_summarize(content: str, instruction: str): Summarize verified text from an earlier step.\n\n"
            "Output ONLY a single JSON object (no markdown prose) with this exact schema:\n"
            "{\n"
            '  "objective": "<concise task goal>",\n'
            '  "steps": [\n'
            "    {\n"
            '      "step_id": 1,\n'
            '      "title": "<short step title>",\n'
            '      "operation_type": "<matching operation type>",\n'
            '      "tool_name": "<exact registered tool name or llm_summarize>",\n'
            '      "arguments": {...},\n'
            '      "dependencies": [],\n'
            '      "expected_result": "<what success looks like>",\n'
            '      "verification": {"kind": "tool_success|file_exists|dir_exists|file_matches_source|file_non_empty", "target_path": "", "source_path": ""}\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Rules:\n"
            "- Never invent file paths; search first when a file location is not guaranteed.\n"
            "- Pass outputs between steps using placeholders like {{step_1.first_match}}, {{step_2.destination_path}}, {{step_3.content}}, {{step_4.summary}}.\n"
            "- Never request shell commands or Python execution.\n"
            f"- Maximum {self._max_steps} steps.\n"
        )

    def _parse_plan_json(
        self,
        task_id: str,
        request_text: str,
        raw_obj: dict[str, Any],
    ) -> TaskPlan | None:
        raw_steps = raw_obj.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            return None
        objective = str(raw_obj.get("objective") or request_text).strip()
        steps: list[PlanStep] = []
        for idx, item in enumerate(raw_steps[: self._max_steps], start=1):
            if not isinstance(item, dict):
                continue
            step_id = int(item.get("step_id") or idx)
            title = str(item.get("title") or f"Step {step_id}").strip()
            op_type = str(item.get("operation_type") or FilesystemIntent.GENERAL).strip().upper()
            tool_name = str(item.get("tool_name") or "").strip()
            args = item.get("arguments")
            if not isinstance(args, dict):
                args = {}
            deps_raw = item.get("dependencies") or []
            deps = [int(d) for d in deps_raw if isinstance(d, (int, str)) and str(d).isdigit()]
            expected = str(item.get("expected_result") or "").strip()
            ver_raw = item.get("verification")
            ver = (
                VerificationSpec.model_validate(ver_raw)
                if isinstance(ver_raw, dict)
                else VerificationSpec(kind="tool_success")
            )
            if not tool_name:
                continue
            steps.append(
                PlanStep(
                    step_id=step_id,
                    title=title,
                    operation_type=op_type,
                    tool_name=tool_name,
                    arguments=args,
                    dependencies=deps,
                    expected_result=expected,
                    retry_policy=RetryPolicy(max_retries=self._max_retries),
                    verification=ver,
                )
            )
        if not steps:
            return None
        try:
            return TaskPlan(
                task_id=task_id,
                original_request=request_text,
                objective=objective,
                steps=steps,
            )
        except Exception:
            return None

    def _deterministic_plan(
        self,
        task_id: str,
        request_text: str,
        op_spec: OperationSpec,
    ) -> TaskPlan | None:
        """Deterministic structured plan builder for well-defined local/cloud workflows."""
        text = request_text.strip()
        low = text.lower()

        # 0. Multi-step Web Research workflow
        if op_spec.operation == FilesystemIntent.WEB_RESEARCH:
            return build_web_research_plan(
                task_id,
                text,
                max_retries=self._max_retries,
            )

        # 0b. Deterministic explicit-URL or named-site browser task
        if op_spec.operation == FilesystemIntent.BROWSER_TASK:
            site_map = {
                "google": "https://www.google.com",
                "youtube": "https://www.youtube.com",
                "pinterest": "https://www.pinterest.com",
                "bing": "https://www.bing.com",
                "duckduckgo": "https://duckduckgo.com",
                "wikipedia": "https://www.wikipedia.org",
                "github": "https://github.com",
            }
            site_search_m = re.search(
                r"\bopen\s+(google|youtube|pinterest|bing|duckduckgo|wikipedia|github)\b.*?\bsearch\s+(?:for\s+)?(.+?)(?:,\s*(?:and\s+)?(?:tell|return|give|show|extract|summarize|list|open|play|watch|select)|\band\s+(?:open|play|watch|select)\b|\.|$)",
                text,
                re.IGNORECASE,
            )
            if site_search_m:
                site_key = site_search_m.group(1).lower()
                query_str = site_search_m.group(2).strip(" .,'\"")
                site_url = site_map[site_key]
                base_steps = [
                    PlanStep(
                        step_id=1,
                        title=f"Open visible browser at {site_key.title()}",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_open",
                        arguments={"url": site_url, "headless": False},
                        dependencies=[],
                        expected_result=f"{site_key.title()} loaded in visible browser.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=2,
                        title="Observe landing page",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_read_page",
                        arguments={"max_chars": 4000},
                        dependencies=[1],
                        expected_result="Landing page observed.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=3,
                        title="Inspect page to identify search input",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_inspect",
                        arguments={},
                        dependencies=[2],
                        expected_result="Search input selector identified.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=4,
                        title="Click identified search input",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_click",
                        arguments={"target": "{{step_3.search_selector}}"},
                        dependencies=[3],
                        expected_result="Search input focused.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=5,
                        title=f"Type search query '{query_str}'",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_type",
                        arguments={"text": query_str, "target": "", "clear_first": True},
                        dependencies=[4],
                        expected_result="Search query typed into focused input.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=6,
                        title="Submit search query",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_press_key",
                        arguments={"key": "Enter"},
                        dependencies=[5],
                        expected_result="Search results loaded.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=7,
                        title="Read search results page",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_read_page",
                        arguments={"max_chars": 8000},
                        dependencies=[6],
                        expected_result="Results text captured.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                    PlanStep(
                        step_id=8,
                        title="Extract visible result links and titles",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_extract_links",
                        arguments={"max_links": 20},
                        dependencies=[7],
                        expected_result="Result titles and links extracted.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    ),
                ]
                if re.search(r"\b(open|select|click|play|watch)\s+(?:the\s+)?first\b", low):
                    base_steps.append(
                        PlanStep(
                            step_id=9,
                            title="Open first suitable search result",
                            operation_type=FilesystemIntent.BROWSER_TASK,
                            tool_name="browser_navigate",
                            arguments={"url": "{{step_8.first_result_link}}"},
                            dependencies=[8],
                            expected_result="First search result opened.",
                            retry_policy=RetryPolicy(max_retries=self._max_retries),
                            verification=VerificationSpec(kind="tool_success"),
                        )
                    )
                    if re.search(r"\b(play|watch)\b", low):
                        base_steps.append(
                            PlanStep(
                                step_id=10,
                                title="Start and verify media playback",
                                operation_type=FilesystemIntent.BROWSER_TASK,
                                tool_name="browser_play_media",
                                arguments={"timeout_ms": 5000},
                                dependencies=[9],
                                expected_result="Media playback verified.",
                                retry_policy=RetryPolicy(max_retries=0),
                                verification=VerificationSpec(kind="tool_success"),
                            )
                        )
                return TaskPlan(
                    task_id=task_id,
                    original_request=text,
                    objective=f"Open {site_key.title()}, search for '{query_str}', and inspect results",
                    steps=base_steps,
                )

            url_m = re.search(r"https?://[^\s,'\"]+", text)
            if url_m and not any(w in low for w in ("click", "type", "fill", "login", "submit", "form", "tab")):
                target_url = url_m.group(0).rstrip(".,;)")
                steps: list[PlanStep] = [
                    PlanStep(
                        step_id=1,
                        title=f"Open {target_url} in browser",
                        operation_type=FilesystemIntent.BROWSER_TASK,
                        tool_name="browser_open",
                        arguments={"url": target_url, "headless": True},
                        dependencies=[],
                        expected_result="Browser opened at target URL.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                        verification=VerificationSpec(kind="tool_success"),
                    )
                ]
                prev_id = 1
                next_id = 2
                if "screenshot" in low:
                    steps.append(
                        PlanStep(
                            step_id=next_id,
                            title="Capture browser screenshot",
                            operation_type=FilesystemIntent.BROWSER_TASK,
                            tool_name="browser_take_screenshot",
                            arguments={},
                            dependencies=[prev_id],
                            expected_result="Screenshot saved.",
                            retry_policy=RetryPolicy(max_retries=self._max_retries),
                            verification=VerificationSpec(kind="tool_success"),
                        )
                    )
                    prev_id = next_id
                    next_id += 1
                if any(w in low for w in ("link", "links", "extract")):
                    steps.append(
                        PlanStep(
                            step_id=next_id,
                            title="Extract links from page",
                            operation_type=FilesystemIntent.BROWSER_TASK,
                            tool_name="browser_extract_links",
                            arguments={"max_links": 30},
                            dependencies=[prev_id],
                            expected_result="Page links extracted.",
                            retry_policy=RetryPolicy(max_retries=self._max_retries),
                            verification=VerificationSpec(kind="tool_success"),
                        )
                    )
                    prev_id = next_id
                    next_id += 1
                if len(steps) == 1 or any(w in low for w in ("read", "summar", "content", "text", "title", "what")):
                    steps.append(
                        PlanStep(
                            step_id=next_id,
                            title="Read browser page content",
                            operation_type=FilesystemIntent.BROWSER_TASK,
                            tool_name="browser_read_page",
                            arguments={"max_chars": 8000},
                            dependencies=[prev_id],
                            expected_result="Page text read.",
                            retry_policy=RetryPolicy(max_retries=self._max_retries),
                            verification=VerificationSpec(kind="tool_success"),
                        )
                    )
                return TaskPlan(
                    task_id=task_id,
                    original_request=text,
                    objective=f"Browse {target_url}",
                    steps=steps,
                )

            # General multi-step browser tasks: break compound prompts into clear, easy sequential sub-tasks.
            start_url = self._infer_browser_start_url(text)
            subtasks = self._split_browser_subtasks(text)
            return self._build_browser_subtask_plan(
                task_id=task_id,
                original_request=text,
                start_url=start_url,
                subtasks=subtasks,
            )

        # 1. Search + Copy + Read + Summarize + Save workflow
        if (
            any(w in low for w in ("find", "search"))
            and "copy" in low
            and any(w in low for w in ("summar", "read"))
            and any(w in low for w in ("save", "create", "write"))
        ):
            return self._build_search_copy_summarize_plan(task_id, text)

        # 2. Create directory + file(s) + write/append/copy/summarize/verify workflow
        dir_match = re.search(
            r"(?:create|make)\s+(?:a\s+)?(?:folder|directory|dir)\s+(?:named\s+|called\s+)?['\"]?([^\s,'\"\.]+)['\"]?",
            text,
            re.IGNORECASE,
        )
        file_names = re.findall(
            r"\b([A-Za-z0-9_\-]+\.[A-Za-z0-9]{1,8})\b",
            text,
        )
        # Deduplicate while preserving order
        unique_files: list[str] = []
        for fn in file_names:
            if fn not in unique_files:
                unique_files.append(fn)

        if dir_match and unique_files:
            return self._build_create_workflow_plan(
                task_id=task_id,
                text=text,
                folder_name=dir_match.group(1).strip(),
                file_names=unique_files,
            )

        # 3. Single-step deterministic search fallback
        if op_spec.operation == FilesystemIntent.SEARCH_FILES:
            parsed_q = parse_search_query(text)
            if parsed_q.search_kind == "content" and parsed_q.content_query:
                tool_name = "search_files_by_content"
                args: dict[str, Any] = {
                    "content_query": parsed_q.content_query,
                    "directory": parsed_q.location or "",
                    "extensions": parsed_q.extension or "",
                    "filename_hint": parsed_q.filename or "",
                }
            elif parsed_q.search_kind == "extension" and parsed_q.extension:
                tool_name = "search_files_by_extension"
                args = {
                    "extensions": parsed_q.extension,
                    "directory": parsed_q.location or "",
                    "filename_hint": parsed_q.filename or "",
                }
            else:
                tool_name = "search_files_by_name"
                args = {
                    "query": parsed_q.filename or text,
                    "directory": parsed_q.location or "",
                    "exact_only": parsed_q.exact_only,
                }
            return TaskPlan(
                task_id=task_id,
                original_request=text,
                objective=f"Search files for '{parsed_q.filename or text}'",
                steps=[
                    PlanStep(
                        step_id=1,
                        title="Search matching files",
                        operation_type=FilesystemIntent.SEARCH_FILES,
                        tool_name=tool_name,
                        arguments=args,
                        expected_result="Matching files returned.",
                        retry_policy=RetryPolicy(max_retries=self._max_retries),
                    )
                ],
            )

        # 4. Context-aware "Move that file to <dest>"
        if op_spec.operation == FilesystemIntent.MOVE_FILE and re.search(r"\b(that\s+file|it)\b", low):
            ctx_path = self._fs_context.resolve_reference("that file", "file", self._permissions)
            dest_m = re.search(r"\bto\s+([^\s,]+)", text, re.IGNORECASE)
            if ctx_path is not None and dest_m:
                dest_dir = self._resolve_folder_hint(dest_m.group(1))
                return TaskPlan(
                    task_id=task_id,
                    original_request=text,
                    objective=f"Move '{ctx_path.name}' to '{dest_dir}'",
                    steps=[
                        PlanStep(
                            step_id=1,
                            title=f"Move {ctx_path.name}",
                            operation_type=FilesystemIntent.MOVE_FILE,
                            tool_name="move_file",
                            arguments={"source_path": str(ctx_path), "destination_directory": dest_dir},
                            expected_result=f"{ctx_path.name} moved to {dest_dir}.",
                            verification=VerificationSpec(kind="file_exists", target_path="{{step_1.new_path}}"),
                        )
                    ],
                )

        return None

    def _build_create_workflow_plan(
        self,
        *,
        task_id: str,
        text: str,
        folder_name: str,
        file_names: list[str],
    ) -> TaskPlan:
        """Build a sequential multi-step plan for creating a folder and files with content/summary/copy/verify."""
        low = text.lower()
        base_dir = self._default_base_dir()
        for known in ("documents", "downloads", "desktop"):
            if re.search(rf"\bin\s+(?:my\s+)?{known}\b", low):
                resolved_known = self._resolve_folder_hint(known)
                if resolved_known:
                    base_dir = Path(resolved_known)
                    break

        folder_path = str((base_dir / folder_name).resolve())
        steps: list[PlanStep] = [
            PlanStep(
                step_id=1,
                title=f"Create folder {folder_name}",
                operation_type=FilesystemIntent.CREATE_DIRECTORY,
                tool_name="create_directory",
                arguments={"path": folder_path},
                expected_result=f"Directory {folder_path} exists.",
                verification=VerificationSpec(kind="dir_exists", target_path="{{step_1.created_path}}"),
            )
        ]

        # Extract quoted or unquoted primary write content (e.g. "write Hello from ZETRO." or "with content 'Hello'")
        quoted_m = re.search(
            r"(?:with\s+content|saying|containing|write)\s+['\"]([^'\"]+)['\"]",
            text,
            re.IGNORECASE,
        )
        unquoted_write_m = re.search(
            r"\bwrite\s+([^.\n]+?)(?=(?:\.\s*(?:then|finally|after|next)\b|[.!?\n]|$))",
            text,
            re.IGNORECASE,
        )
        primary_content = (
            quoted_m.group(1).strip()
            if quoted_m
            else (
                unquoted_write_m.group(1).strip()
                if unquoted_write_m
                else f"Created by ZETRO for {file_names[0]}"
            )
        )

        # Check if a second file is a summary of the first file
        wants_summary = bool(re.search(r"\bsummar(?:y|ize)\b", low)) and len(file_names) >= 2
        wants_append = re.search(r"\bappend\s+['\"]?([^'\"\.\n]+)['\"]?", text, re.IGNORECASE)
        wants_copy = re.search(r"\bcopy\s+(?:it|the\s+file|[^\s]+)\s+to\s+(?:another\s+folder\s+)?['\"]?([^\s,'\"\.]+)['\"]?", text, re.IGNORECASE)
        wants_verify = bool(re.search(r"\b(verify|read\s+back|check|report\s+their\s+contents)\b", low))

        next_id = 2
        created_file_steps: list[tuple[int, str]] = []

        # Step 2: Create primary file
        first_file = file_names[0]
        first_path = f"{{{{step_1.created_path}}}}/{first_file}"
        steps.append(
            PlanStep(
                step_id=next_id,
                title=f"Create {first_file} and write content",
                operation_type=FilesystemIntent.CREATE_FILE,
                tool_name="create_text_file",
                arguments={"path": first_path, "content": primary_content, "overwrite": True},
                dependencies=[1],
                expected_result=f"{first_file} created with requested content.",
                verification=VerificationSpec(
                    kind="content_contains",
                    target_path=f"{{{{step_{next_id}.file_path}}}}",
                    expected_text=primary_content,
                ),
            )
        )
        first_file_step = next_id
        created_file_steps.append((first_file_step, first_file))
        next_id += 1

        # Optional append step
        if wants_append:
            append_text = wants_append.group(1).strip()
            steps.append(
                PlanStep(
                    step_id=next_id,
                    title=f"Append content to {first_file}",
                    operation_type=FilesystemIntent.APPEND_FILE,
                    tool_name="append_file",
                    arguments={"path": f"{{{{step_{first_file_step}.file_path}}}}", "content": append_text},
                    dependencies=[first_file_step],
                    expected_result=f"Appended content to {first_file}.",
                    verification=VerificationSpec(
                        kind="content_contains",
                        target_path=f"{{{{step_{first_file_step}.file_path}}}}",
                        expected_text=append_text,
                    ),
                )
            )
            next_id += 1

        # Optional copy step
        if wants_copy:
            dest_name = wants_copy.group(1).strip()
            dest_dir = str((base_dir / dest_name).resolve())
            steps.append(
                PlanStep(
                    step_id=next_id,
                    title=f"Create destination folder {dest_name}",
                    operation_type=FilesystemIntent.CREATE_DIRECTORY,
                    tool_name="create_directory",
                    arguments={"path": dest_dir},
                    dependencies=[first_file_step],
                    verification=VerificationSpec(kind="dir_exists", target_path=f"{{{{step_{next_id}.created_path}}}}"),
                )
            )
            dest_dir_step = next_id
            next_id += 1
            steps.append(
                PlanStep(
                    step_id=next_id,
                    title=f"Copy {first_file} to {dest_name}",
                    operation_type=FilesystemIntent.COPY_FILE,
                    tool_name="copy_file",
                    arguments={
                        "source_path": f"{{{{step_{first_file_step}.file_path}}}}",
                        "destination_directory": f"{{{{step_{dest_dir_step}.created_path}}}}",
                        "overwrite": True,
                    },
                    dependencies=[first_file_step, dest_dir_step],
                    verification=VerificationSpec(
                        kind="file_matches_source",
                        source_path=f"{{{{step_{first_file_step}.file_path}}}}",
                        target_path=f"{{{{step_{next_id}.destination_path}}}}",
                    ),
                )
            )
            next_id += 1

        # Optional summary file workflow or additional sequential files
        if wants_summary:
            read_step_id = next_id
            steps.append(
                PlanStep(
                    step_id=read_step_id,
                    title=f"Read {first_file} for summary",
                    operation_type=FilesystemIntent.READ_FILE,
                    tool_name="read_file",
                    arguments={"path": f"{{{{step_{first_file_step}.file_path}}}}"},
                    dependencies=[first_file_step],
                    expected_result=f"Read {first_file} content.",
                )
            )
            next_id += 1

            sum_step_id = next_id
            steps.append(
                PlanStep(
                    step_id=sum_step_id,
                    title=f"Generate summary of {first_file}",
                    operation_type=FilesystemIntent.GENERAL,
                    tool_name="llm_summarize",
                    arguments={
                        "content": f"{{{{step_{read_step_id}.content}}}}",
                        "instruction": f"Create a short, factual summary of {first_file}.",
                    },
                    dependencies=[read_step_id],
                    expected_result="Summary generated.",
                )
            )
            next_id += 1

            second_file = file_names[1]
            second_step_id = next_id
            steps.append(
                PlanStep(
                    step_id=second_step_id,
                    title=f"Create {second_file} with summary",
                    operation_type=FilesystemIntent.CREATE_FILE,
                    tool_name="create_text_file",
                    arguments={
                        "path": f"{{{{step_1.created_path}}}}/{second_file}",
                        "content": f"{{{{step_{sum_step_id}.summary}}}}",
                        "overwrite": True,
                    },
                    dependencies=[1, sum_step_id],
                    expected_result=f"{second_file} created with summary.",
                    verification=VerificationSpec(
                        kind="file_non_empty",
                        target_path=f"{{{{step_{second_step_id}.file_path}}}}",
                    ),
                )
            )
            created_file_steps.append((second_step_id, second_file))
            next_id += 1
            extra_files = file_names[2:]
        else:
            extra_files = file_names[1:]

        prev_dep = next_id - 1
        for extra_file in extra_files:
            extra_id = next_id
            steps.append(
                PlanStep(
                    step_id=extra_id,
                    title=f"Create {extra_file}",
                    operation_type=FilesystemIntent.CREATE_FILE,
                    tool_name="create_text_file",
                    arguments={
                        "path": f"{{{{step_1.created_path}}}}/{extra_file}",
                        "content": f"Created by ZETRO for {extra_file}",
                        "overwrite": True,
                    },
                    dependencies=[1, prev_dep],
                    expected_result=f"{extra_file} created.",
                    verification=VerificationSpec(
                        kind="file_non_empty",
                        target_path=f"{{{{step_{extra_id}.file_path}}}}",
                    ),
                )
            )
            created_file_steps.append((extra_id, extra_file))
            prev_dep = extra_id
            next_id += 1

        # Final read-back verification steps when requested (or for multi-step write tasks)
        if wants_verify or wants_summary:
            for f_step_id, f_name in created_file_steps:
                if wants_summary and f_step_id == first_file_step:
                    # Already read in read_step_id; read again only if explicitly verifying both at the end
                    pass
                steps.append(
                    PlanStep(
                        step_id=next_id,
                        title=f"Verify and read {f_name}",
                        operation_type=FilesystemIntent.READ_FILE,
                        tool_name="read_file",
                        arguments={"path": f"{{{{step_{f_step_id}.file_path}}}}"},
                        dependencies=[f_step_id],
                        expected_result=f"Verified {f_name} contents.",
                    )
                )
                next_id += 1

        return TaskPlan(
            task_id=task_id,
            original_request=text,
            objective=f"Create folder '{folder_name}' and complete requested file operations",
            steps=steps,
        )

    def _build_search_copy_summarize_plan(self, task_id: str, text: str) -> TaskPlan:
        file_m = re.search(r"\b([A-Za-z0-9_\-\.]+\.[A-Za-z0-9]{1,8})\b", text)
        target_filename = file_m.group(1) if file_m else "target.txt"

        # Destination summary filename (e.g. deep_summary.txt)
        all_files = re.findall(r"\b([A-Za-z0-9_\-]+\.[A-Za-z0-9]{1,8})\b", text)
        summary_name = (
            all_files[-1]
            if len(all_files) >= 2 and all_files[-1].lower() != target_filename.lower()
            else f"{Path(target_filename).stem}_summary.txt"
        )

        # Infer source and destination directories from phrasing
        src_dir = ""
        if re.search(r"\bdownloads?\b", text, re.IGNORECASE):
            src_dir = self._resolve_folder_hint("Downloads")
        elif self._permissions.allowed_dirs:
            # Prefer a subdir named Downloads inside allowed_dirs if present (for isolated tests)
            dl_sub = self._permissions.allowed_dirs[0] / "Downloads"
            src_dir = str(dl_sub) if dl_sub.is_dir() else str(self._permissions.allowed_dirs[0])

        dst_dir = ""
        if re.search(r"\bdocuments?\b", text, re.IGNORECASE):
            doc_sub = self._default_base_dir() / "Documents"
            dst_dir = str(doc_sub) if doc_sub.is_dir() else self._resolve_folder_hint("Documents")
        else:
            dst_dir = str(self._default_base_dir())

        summary_path = str((Path(dst_dir) / summary_name).resolve())

        return TaskPlan(
            task_id=task_id,
            original_request=text,
            objective=f"Find {target_filename}, copy to {dst_dir}, summarize, and save {summary_name}",
            steps=[
                PlanStep(
                    step_id=1,
                    title=f"Search for {target_filename}",
                    operation_type=FilesystemIntent.SEARCH_FILES,
                    tool_name="search_files_by_name",
                    arguments={"query": target_filename, "directory": src_dir, "exact_only": False},
                    expected_result=f"Locate {target_filename}",
                    retry_policy=RetryPolicy(max_retries=self._max_retries),
                ),
                PlanStep(
                    step_id=2,
                    title=f"Copy {target_filename} to destination",
                    operation_type=FilesystemIntent.COPY_FILE,
                    tool_name="copy_file",
                    arguments={
                        "source_path": "{{step_1.first_match}}",
                        "destination_directory": dst_dir,
                        "overwrite": True,
                    },
                    dependencies=[1],
                    expected_result=f"Copied {target_filename} to {dst_dir}",
                    verification=VerificationSpec(
                        kind="file_matches_source",
                        source_path="{{step_1.first_match}}",
                        target_path="{{step_2.destination_path}}",
                    ),
                ),
                PlanStep(
                    step_id=3,
                    title="Read copied file",
                    operation_type=FilesystemIntent.READ_FILE,
                    tool_name="read_file",
                    arguments={"path": "{{step_2.destination_path}}"},
                    dependencies=[2],
                    expected_result="Read file contents",
                    verification=VerificationSpec(kind="tool_success"),
                ),
                PlanStep(
                    step_id=4,
                    title="Generate short summary",
                    operation_type=FilesystemIntent.GENERAL,
                    tool_name="llm_summarize",
                    arguments={
                        "content": "{{step_3.content}}",
                        "instruction": "Create a concise, accurate summary of the file content.",
                    },
                    dependencies=[3],
                    expected_result="Short summary generated",
                    verification=VerificationSpec(kind="tool_success"),
                ),
                PlanStep(
                    step_id=5,
                    title=f"Save summary as {summary_name}",
                    operation_type=FilesystemIntent.CREATE_FILE,
                    tool_name="create_text_file",
                    arguments={
                        "path": summary_path,
                        "content": "{{step_4.summary}}",
                        "overwrite": True,
                    },
                    dependencies=[4],
                    expected_result=f"Summary saved at {summary_path}",
                    verification=VerificationSpec(
                        kind="file_non_empty",
                        target_path=summary_path,
                    ),
                ),
            ],
        )

    @staticmethod
    def _infer_browser_start_url(text: str) -> str:
        low = (text or "").lower()
        if any(w in low for w in ("current tab", "current page", "already open")):
            return ""
        known_sites = {
            "gmail": "https://mail.google.com",
            "youtube": "https://www.youtube.com",
            "pinterest": "https://www.pinterest.com",
            "amazon": "https://www.amazon.com",
            "flipkart": "https://www.flipkart.com",
            "github": "https://github.com",
            "wikipedia": "https://www.wikipedia.org",
            "reddit": "https://www.reddit.com",
            "linkedin": "https://www.linkedin.com",
            "whatsapp": "https://web.whatsapp.com",
            "chatgpt": "https://chatgpt.com",
            "instagram": "https://www.instagram.com",
            "facebook": "https://www.facebook.com",
            "twitter": "https://x.com",
            "google": "https://www.google.com",
        }
        for site_name, site_href in known_sites.items():
            if re.search(rf"\b{re.escape(site_name)}\b", low):
                return site_href
        return "https://www.google.com"

    @staticmethod
    def _split_browser_subtasks(text: str) -> list[str]:
        parts = [
            p.strip(" .,\n\t")
            for p in re.split(r"(?:\band\s+then\b|\bthen\b|\bafter\s+that\b|;|,\s*(?:and\s+)?)", text, flags=re.IGNORECASE)
            if p and p.strip(" .,\n\t")
        ]
        # Drop leading pure "open my browser" / "open chrome" preamble when followed by real tasks
        if len(parts) > 1 and re.fullmatch(r"(?:open|launch|start)\s+(?:my\s+)?(?:browser|chrome)", parts[0], re.IGNORECASE):
            parts = parts[1:]
        return parts[:8] if parts else [text.strip()]

    def _build_browser_subtask_plan(
        self,
        *,
        task_id: str,
        original_request: str,
        start_url: str,
        subtasks: list[dict[str, str] | str],
    ) -> TaskPlan:
        steps: list[PlanStep] = [
            PlanStep(
                step_id=1,
                title="Open Chrome browser session",
                operation_type=FilesystemIntent.BROWSER_TASK,
                tool_name="browser_open",
                arguments={"url": start_url, "headless": False},
                dependencies=[],
                expected_result="Chrome session opened visibly.",
                retry_policy=RetryPolicy(max_retries=self._max_retries),
                verification=VerificationSpec(kind="tool_success"),
            )
        ]
        prev_id = 1
        next_id = 2
        for item in subtasks[:8]:
            if isinstance(item, dict):
                title = (item.get("title") or item.get("objective") or "Execute browser sub-task").strip()[:80]
                objective = (item.get("objective") or title).strip()
            else:
                objective = str(item).strip()
                title = objective[:80]
            if not objective:
                continue
            steps.append(
                PlanStep(
                    step_id=next_id,
                    title=title,
                    operation_type=FilesystemIntent.BROWSER_TASK,
                    tool_name="browser_hybrid_agent",
                    arguments={"objective": objective, "max_steps": 6},
                    dependencies=[prev_id],
                    expected_result=f"Completed sub-task: {title}",
                    retry_policy=RetryPolicy(max_retries=self._max_retries),
                    verification=VerificationSpec(kind="tool_success"),
                )
            )
            prev_id = next_id
            next_id += 1
        if len(steps) == 1:
            steps.append(
                PlanStep(
                    step_id=2,
                    title="Execute task via Hybrid Vision + DOM agent",
                    operation_type=FilesystemIntent.BROWSER_TASK,
                    tool_name="browser_hybrid_agent",
                    arguments={"objective": original_request, "max_steps": 8},
                    dependencies=[1],
                    expected_result="Browser objective completed and verified.",
                    retry_policy=RetryPolicy(max_retries=self._max_retries),
                    verification=VerificationSpec(kind="tool_success"),
                )
            )
        return TaskPlan(
            task_id=task_id,
            original_request=original_request,
            objective=original_request,
            steps=steps,
        )

    def _decompose_browser_task_with_ai(
        self,
        provider: Any,
        task_id: str,
        request_text: str,
    ) -> TaskPlan | None:
        if provider is None or not hasattr(provider, "generate"):
            return None
        prompt = (
            "You are ZETRO's Browser Task Decomposer. Carefully read the user's request and break it down "
            "into a clear sequence of small, easy, atomic browser sub-tasks to perform one by one.\n"
            "Return ONLY a valid JSON object (no markdown fences) with:\n"
            '  {"start_url": "https://...", "subtasks": [{"title": "<short step title>", "objective": "<clear single-step instruction>"}]}\n'
            "Rules:\n"
            "- Keep each subtask simple and focused on ONE clear action or milestone (e.g. search, open first result, read content).\n"
            "- Keep between 1 and 6 subtasks.\n"
            "- start_url must be a valid https:// URL (or empty string if user said current tab)."
        )
        try:
            resp = provider.generate(
                [
                    ChatMessage(role="system", content=prompt),
                    ChatMessage(role="user", content=request_text),
                ]
            )
            raw = getattr(resp, "content", "") or ""
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return None
            data = json.loads(m.group(0))
            subtasks = data.get("subtasks")
            if not isinstance(subtasks, list) or not subtasks:
                return None
            start_url = str(data.get("start_url") or "").strip()
            if not start_url or not start_url.startswith(("http://", "https://")):
                start_url = self._infer_browser_start_url(request_text)
            return self._build_browser_subtask_plan(
                task_id=task_id,
                original_request=request_text,
                start_url=start_url,
                subtasks=subtasks,
            )
        except Exception:
            return None

    def create_plan(
        self,
        *,
        task_id: str,
        request_text: str,
        op_spec: OperationSpec | None = None,
        task_memories: list[TaskMemoryRecord] | None = None,
        allow_model_planning: bool = True,
    ) -> PlanOutcome:
        """Build a validated TaskPlan using the active provider with deterministic fallback."""
        spec = op_spec or build_operation_spec(request_text)
        if spec.operation == FilesystemIntent.AMBIGUOUS:
            return PlanOutcome(
                clarification_needed=spec.clarification_needed or spec.reason,
                error=spec.clarification_needed or spec.reason,
            )

        decision = self._router.resolve_for_query(request_text)
        provider_key = decision.provider_key
        provider = self._router.get_provider(provider_key)
        last_provider = provider_key
        last_model = provider.model
        last_reason = decision.reason

        if (
            (self._prefer_local and getattr(provider, "name", provider_key) == "local")
            or spec.operation == FilesystemIntent.WEB_RESEARCH
        ):
            fast_det = self._deterministic_plan(task_id, request_text, spec)
            if fast_det is not None:
                return PlanOutcome(
                    plan=fast_det,
                    provider=last_provider,
                    model=last_model,
                    routing_reason=last_reason,
                    used_fallback=True,
                )

        if spec.operation == FilesystemIntent.BROWSER_TASK:
            # Prefer fast deterministic plans for explicit URL or simple site-search patterns;
            # for complex/general browser requests, let the AI break them into easy sequential subtasks.
            if allow_model_planning and not (
                self._prefer_local and getattr(provider, "name", provider_key) == "local"
            ):
                low_req = request_text.lower()
                is_simple_site_search = bool(
                    re.search(
                        r"\bopen\s+(google|youtube|pinterest|bing|duckduckgo|wikipedia|github)\b.*?\bsearch\b",
                        low_req,
                    )
                    or re.search(r"https?://[^\s'\"]+", request_text, re.IGNORECASE)
                )
                if not is_simple_site_search:
                    ai_plan = self._decompose_browser_task_with_ai(provider, task_id, request_text)
                    if ai_plan is not None:
                        return PlanOutcome(
                            plan=ai_plan,
                            provider=last_provider,
                            model=last_model,
                            routing_reason=last_reason,
                            used_fallback=False,
                        )

            fast_det = self._deterministic_plan(task_id, request_text, spec)
            if fast_det is not None:
                return PlanOutcome(
                    plan=fast_det,
                    provider=last_provider,
                    model=last_model,
                    routing_reason=last_reason,
                    used_fallback=True,
                )

        if allow_model_planning:
            for attempt_idx, simpler in enumerate((False, True)):
                prompt = self._build_plan_prompt(
                    request_text,
                    spec,
                    task_memories=task_memories,
                    simpler=simpler,
                )
                messages = [
                    ChatMessage(role="system", content=prompt),
                    ChatMessage(role="user", content=request_text),
                ]
                try:
                    resp = provider.generate(messages)
                    if not isinstance(getattr(resp, "content", None), str):
                        return PlanOutcome(
                            provider=last_provider,
                            model=last_model,
                            routing_reason=last_reason,
                        )
                    last_provider = resp.provider
                    last_model = resp.model
                except ProviderError as exc:
                    # Respect manual/local choice: never silently switch to cloud on local failure
                    det = self._deterministic_plan(task_id, request_text, spec)
                    if det is not None:
                        return PlanOutcome(
                            plan=det,
                            provider=last_provider,
                            model=last_model,
                            routing_reason=last_reason,
                            used_fallback=True,
                        )
                    return PlanOutcome(
                        provider=last_provider,
                        model=last_model,
                        routing_reason=last_reason,
                        error=str(exc),
                    )

                if resp.tool_calls:
                    return PlanOutcome(
                        provider=last_provider,
                        model=last_model,
                        routing_reason=last_reason,
                        reactive_response=replace_routing(resp, last_reason),
                    )

                raw_obj = _extract_json_dict(resp.content)
                if raw_obj is not None:
                    # If model returned a reactive tool_call / final_answer, return reactive_response
                    if "action" in raw_obj and "steps" not in raw_obj:
                        return PlanOutcome(
                            provider=last_provider,
                            model=last_model,
                            routing_reason=last_reason,
                            reactive_response=replace_routing(resp, last_reason),
                        )
                    plan = self._parse_plan_json(task_id, request_text, raw_obj)
                    if plan is not None:
                        return PlanOutcome(
                            plan=plan,
                            provider=last_provider,
                            model=last_model,
                            routing_reason=last_reason,
                        )

                self._logger.info(
                    "Model '%s' plan attempt %d did not yield valid TaskPlan JSON; %s",
                    last_model,
                    attempt_idx + 1,
                    "retrying with simpler prompt" if not simpler else "trying deterministic fallback",
                )

        det_plan = self._deterministic_plan(task_id, request_text, spec)
        if det_plan is not None:
            return PlanOutcome(
                plan=det_plan,
                provider=last_provider,
                model=last_model,
                routing_reason=last_reason,
                used_fallback=True,
            )

        return PlanOutcome(
            provider=last_provider,
            model=last_model,
            routing_reason=last_reason,
            error=(
                f"Could not produce a valid execution plan using {last_provider} ({last_model}). "
                "Please clarify the target file, directory, or desired action."
            ),
        )


def replace_routing(resp: ProviderResponse, reason: str) -> ProviderResponse:
    from dataclasses import replace

    return replace(resp, routing_reason=reason)
