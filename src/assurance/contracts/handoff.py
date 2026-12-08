"""Handoff contracts: the only things that cross the supervisor <-> specialist boundary.

    supervisor --HandoffRequest--> specialist --HandoffResult--> supervisor

A specialist sees the step objective plus a typed slice of case state (evidence refs,
identity links, results, findings). It never sees another agent's transcript. The
supervisor sees typed results, never tool chatter.

Artifacts in a result (evidence, links, test results, findings, decision requests) are
produced by tools, which validate them. The model only chooses the status and writes
the summary - so nothing in a result is unbacked model text.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .case import CaseInfo
from .common import SCHEMA_VERSION, AgentName, Contract, SpecialistName, System, new_id, utcnow
from .evidence import EvidenceRef, IdentityLink
from .findings import ControlTestResult, Finding
from .human import HumanDecisionRequest


class EvidenceRequest(Contract):
    """Feedback from a specialist: "I can't conclude without this." Drives plan revision."""

    system: System
    need: str
    reason: str


class HandoffRequest(Contract):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    handoff_id: str = Field(default_factory=lambda: new_id("ho"))
    case: CaseInfo
    step_id: str
    plan_version: int
    from_agent: AgentName = AgentName.SUPERVISOR
    to_agent: SpecialistName
    objective: str
    systems: list[System]
    evidence: list[EvidenceRef] = Field(default_factory=list)
    identities: list[IdentityLink] = Field(default_factory=list)
    test_results: list[ControlTestResult] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)


class HandoffStatus(StrEnum):
    COMPLETED = "completed"
    NEEDS_EVIDENCE = "needs_evidence"  # evidence_requests set -> supervisor revises the plan
    NEEDS_HUMAN = "needs_human"  # derived when tools queued human decision requests
    FAILED = "failed"


class HandoffResult(Contract):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    handoff_id: str
    run_id: str
    step_id: str
    agent: SpecialistName
    status: HandoffStatus
    summary: str
    evidence: list[EvidenceRef] = Field(default_factory=list)
    identities: list[IdentityLink] = Field(default_factory=list)
    test_results: list[ControlTestResult] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    evidence_requests: list[EvidenceRequest] = Field(default_factory=list)
    human_requests: list[HumanDecisionRequest] = Field(default_factory=list)
    blocked_systems: list[System] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _status_consistent(self) -> HandoffResult:
        if self.status == HandoffStatus.NEEDS_EVIDENCE and not self.evidence_requests:
            raise ValueError("status=needs_evidence requires evidence_requests")
        if self.status == HandoffStatus.NEEDS_HUMAN and not self.human_requests:
            raise ValueError("status=needs_human requires human_requests")
        if self.status == HandoffStatus.FAILED and not self.error:
            raise ValueError("status=failed requires error")
        return self

    @property
    def needs_replan(self) -> bool:
        return bool(self.evidence_requests or self.blocked_systems or self.status == HandoffStatus.FAILED)


class HandoffRecord(Contract):
    request: HandoffRequest
    result: HandoffResult


class SubmitResultInput(BaseModel):
    """Schema of the `submit_result` tool every specialist calls to end its run."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "needs_evidence", "failed"]
    summary: str = Field(description="For the supervisor: what you did and what you concluded")
    evidence_requests: list[EvidenceRequest] = Field(
        description="Evidence you need but could not get from your tools; required for needs_evidence")
    blocked_systems: list[System] = Field(description="Systems you could not reach after retrying")
    error: str | None = Field(description="Required when status=failed")
