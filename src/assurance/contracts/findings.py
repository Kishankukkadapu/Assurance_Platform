"""Control test results and findings. Every conclusion cites evidence."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field, model_validator

from .common import Contract, System, utcnow


class ControlRule(StrEnum):
    ACCESS_REMOVED_WITHIN_SLA = "access_removed_within_sla"
    NO_ACTIVITY_AFTER_TERMINATION = "no_activity_after_termination"
    OFFBOARDING_TICKET_ACCURATE = "offboarding_ticket_accurate"


class Outcome(StrEnum):
    PASS = "pass"
    EXCEPTION = "exception"
    UNTESTED = "untested"  # scope limitation: evidence could not be obtained


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


RULE_SEVERITY = {
    ControlRule.ACCESS_REMOVED_WITHIN_SLA: Severity.MEDIUM,
    ControlRule.NO_ACTIVITY_AFTER_TERMINATION: Severity.HIGH,
    ControlRule.OFFBOARDING_TICKET_ACCURATE: Severity.LOW,
}


def make_test_id(rule: ControlRule, system: System, account_id: str) -> str:
    """Deterministic: re-testing the same thing replaces the earlier result instead of duplicating it."""
    return f"{rule.value}:{system.value}:{account_id}"


class ControlTestResult(Contract):
    test_id: str
    rule: ControlRule
    system: System
    account_id: str
    outcome: Outcome
    rationale: str
    evidence_ids: list[str] = Field(default_factory=list)
    exception_memory_id: str | None = None  # an accepted exception (memory) that was relied on
    tested_at: datetime = Field(default_factory=utcnow)
    run_id: str | None = None

    @model_validator(mode="after")
    def _evidence_backed(self) -> ControlTestResult:
        if self.outcome != Outcome.UNTESTED and not self.evidence_ids:
            raise ValueError(f"outcome={self.outcome} must cite at least one evidence_id")
        return self


class FindingStatus(StrEnum):
    OPEN = "open"
    REMEDIATION_APPROVED = "remediation_approved"
    REMEDIATED = "remediated"
    RISK_ACCEPTED = "risk_accepted"


class Finding(Contract):
    finding_id: str
    test_id: str
    rule: ControlRule
    system: System
    account_id: str
    severity: Severity
    title: str
    evidence_ids: list[str] = Field(min_length=1)
    status: FindingStatus = FindingStatus.OPEN
    ticket_id: str | None = None
    remediation_evidence_id: str | None = None  # post-fix snapshot, captured by the executor
    accepted_exception_memory_id: str | None = None

    @classmethod
    def from_result(cls, r: ControlTestResult) -> Finding:
        titles = {
            ControlRule.ACCESS_REMOVED_WITHIN_SLA: "Access not removed within SLA",
            ControlRule.NO_ACTIVITY_AFTER_TERMINATION: "Account used after termination",
            ControlRule.OFFBOARDING_TICKET_ACCURATE: "Offboarding ticket closed but access remained",
        }
        return cls(finding_id=f"fnd:{r.test_id}", test_id=r.test_id, rule=r.rule, system=r.system,
                   account_id=r.account_id, severity=RULE_SEVERITY[r.rule],
                   title=f"{titles[r.rule]} ({r.system.value}: {r.account_id})", evidence_ids=r.evidence_ids,
                   status=FindingStatus.RISK_ACCEPTED if r.exception_memory_id else FindingStatus.OPEN,
                   accepted_exception_memory_id=r.exception_memory_id)
