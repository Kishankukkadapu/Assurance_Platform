"""Typed plans.

The supervisor (LLM) writes and revises the plan; code executes it. The LLM never picks
"what runs next" at dispatch time - `plan_engine.next_ready_step` does, from statuses and
dependencies. That split keeps execution deterministic and every change to intent
recorded as a versioned revision.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from .common import Contract, SpecialistName, System, new_id, utcnow


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


TERMINAL = {StepStatus.DONE, StepStatus.FAILED, StepStatus.SKIPPED}


class PlanStep(Contract):
    step_id: str
    agent: SpecialistName
    objective: str
    systems: list[System] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    handoff_ids: list[str] = Field(default_factory=list)
    added_in_version: int = 1
    note: str | None = None


class PlanRevision(Contract):
    version: int  # the version this revision produced
    reason: str
    changes: list[str]  # human-readable, e.g. "add s4 (evidence_collector): pull AWS key activity"
    trigger_handoff_id: str | None = None
    by_guardrail: bool = False
    revised_at: datetime = Field(default_factory=utcnow)


class Plan(Contract):
    plan_id: str = Field(default_factory=lambda: new_id("plan"))
    case_id: str
    version: int = 1
    goal: str
    steps: list[PlanStep]
    revisions: list[PlanRevision] = Field(default_factory=list)

    def step(self, step_id: str) -> PlanStep:
        return next(s for s in self.steps if s.step_id == step_id)

    def replace_step(self, step: PlanStep) -> Plan:
        """Status bookkeeping. Does not bump the version: only revisions change intent."""
        return self.model_copy(update={"steps": [step if s.step_id == step.step_id else s for s in self.steps]})


# ---- What the supervisor LLM produces (structured outputs). Not frozen: drafts get validated, then converted.

class _Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StepDraft(_Draft):
    step_id: str = Field(description="Unique id like s1, s2, ...")
    agent: SpecialistName
    objective: str = Field(description="One self-contained objective for the specialist")
    systems: list[System] = Field(description="Systems this step reads or acts on")
    depends_on: list[str] = Field(description="step_ids that must finish first (earlier steps only)")


class PlanDraft(_Draft):
    goal: str
    steps: list[StepDraft]
    rationale: str = Field(description="One or two sentences on how the plan is structured")


class RevisionOpKind(StrEnum):
    ADD_STEP = "add_step"
    RETRY_STEP = "retry_step"
    SKIP_STEP = "skip_step"


class RevisionOp(_Draft):
    op: RevisionOpKind
    step_id: str = Field(description="For add_step: the new id. Otherwise: the existing step to change")
    new_step: StepDraft | None = Field(description="Required for add_step, otherwise null")
    reason: str


class PlanRevisionDraft(_Draft):
    ops: list[RevisionOp] = Field(description="Empty list if the plan should continue unchanged")
    rationale: str
