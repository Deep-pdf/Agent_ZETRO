"""Data models, Pydantic plan schemas, and status constants for ZETRO's Task Control Center."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TaskStatus:
    """Canonical task lifecycle statuses."""

    QUEUED = "QUEUED"
    ANALYZING = "ANALYZING"
    PLANNING = "PLANNING"
    WAITING_FOR_APPROVAL = "WAITING FOR APPROVAL"
    WAITING_FOR_USER_INPUT = "WAITING FOR USER INPUT"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    RECOVERING = "RECOVERING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    INTERRUPTED = "INTERRUPTED"

    ACTIVE_SET: frozenset[str] = frozenset(
        {
            QUEUED,
            ANALYZING,
            PLANNING,
            WAITING_FOR_APPROVAL,
            WAITING_FOR_USER_INPUT,
            RUNNING,
            VERIFYING,
            RECOVERING,
            PAUSED,
        }
    )
    TERMINAL_SET: frozenset[str] = frozenset(
        {COMPLETED, PARTIALLY_COMPLETED, FAILED, CANCELLED, INTERRUPTED}
    )


class StepStatus:
    """Execution status values for individual plan steps."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    VERIFYING = "VERIFYING"
    RECOVERING = "RECOVERING"
    WAITING_FOR_APPROVAL = "WAITING FOR APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"


class RetryPolicy(BaseModel):
    """Bounded retry configuration for a plan step."""

    max_retries: int = Field(default=2, ge=0, le=5)
    allow_safe_retries: bool = True


class VerificationSpec(BaseModel):
    """Post-step verification procedure."""

    kind: str = "tool_success"
    target_path: str = ""
    source_path: str = ""
    expected_text: str = ""


class PlanStep(BaseModel):
    """Validated single step within an autonomous TaskPlan."""

    step_id: int = Field(ge=1)
    title: str = Field(min_length=1)
    operation_type: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    dependencies: list[int] = Field(default_factory=list)
    expected_result: str = ""
    permission_required: bool = False
    status: str = StepStatus.PENDING
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    verification: VerificationSpec = Field(default_factory=VerificationSpec)
    result_summary: str = ""
    verification_status: str = "PENDING"
    error: str = ""
    attempts: int = Field(default=0, ge=0)

    @field_validator("dependencies")
    @classmethod
    def _deps_must_precede_step(cls, deps: list[int], info) -> list[int]:
        step_id = info.data.get("step_id")
        if step_id is not None:
            for dep in deps:
                if dep < 1 or dep >= step_id:
                    raise ValueError(
                        f"Dependency {dep} for step {step_id} must be between 1 and {step_id - 1}."
                    )
        return deps


class TaskPlan(BaseModel):
    """Structured, validated multi-step execution plan for a ZETRO task."""

    task_id: str = Field(min_length=1)
    original_request: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    steps: list[PlanStep] = Field(min_length=1)
    context: dict[str, Any] = Field(default_factory=dict)
    created_at: str = ""

    @field_validator("steps")
    @classmethod
    def _steps_must_have_sequential_ids(cls, steps: list[PlanStep]) -> list[PlanStep]:
        ids = [s.step_id for s in steps]
        if len(ids) != len(set(ids)):
            raise ValueError("Plan step_id values must be unique.")
        return sorted(steps, key=lambda s: s.step_id)


class TaskMemoryRecord(BaseModel):
    """Structured task memory entry stored separately from permanent user memories."""

    id: int = 0
    task_id: str
    request: str
    objective: str = ""
    status: str
    result_summary: str = ""
    file_refs: list[str] = Field(default_factory=list)
    user_corrections: str = ""
    created_at: str = ""


@dataclass(frozen=True)
class TaskRecord:
    """Represents a persistent task in SQLite."""

    id: str
    title: str
    original_request: str
    description: str
    source: str
    status: str
    progress_percent: int | None
    current_activity: str
    provider: str
    model: str
    created_at: str
    started_at: str | None
    completed_at: str | None
    final_result: str | None
    error_details: str | None
    final_report: str | None
    hidden_from_active: bool = False


@dataclass(frozen=True)
class TaskEvent:
    """A timestamped execution or status-transition event for a task."""

    id: int
    task_id: str
    event_type: str
    status: str | None
    message: str
    created_at: str


@dataclass(frozen=True)
class TaskApproval:
    """Represents a pending or resolved tool/action permission request."""

    id: int
    task_id: str
    action_name: str
    action_detail: str
    decision: str  # PENDING, APPROVED, DENIED
    created_at: str
    decided_at: str | None
