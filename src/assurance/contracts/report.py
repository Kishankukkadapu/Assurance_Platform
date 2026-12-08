"""The case's output. Built deterministically from state - no LLM writes conclusions."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field

from .common import Contract, utcnow
from .evidence import EvidenceRef, IdentityLink
from .findings import ControlTestResult, Finding, Outcome
from .human import HumanDecision
from .plan import Plan


class Conclusion(StrEnum):
    EFFECTIVE = "effective"  # every test passed
    EXCEPTIONS_NOTED = "exceptions_noted"
    SCOPE_LIMITED = "scope_limited"  # something could not be tested


class CaseReport(Contract):
    case_id: str
    employee_id: str
    as_of: datetime
    conclusion: Conclusion
    plan: Plan
    identities: list[IdentityLink]
    test_results: list[ControlTestResult]
    findings: list[Finding]
    decisions: list[HumanDecision]
    evidence_index: list[EvidenceRef]
    generated_at: datetime = Field(default_factory=utcnow)

    @classmethod
    def build(cls, *, case_id: str, employee_id: str, as_of: datetime, plan: Plan,
              identities: list[IdentityLink], results: list[ControlTestResult], findings: list[Finding],
              decisions: list[HumanDecision], evidence: list[EvidenceRef]) -> CaseReport:
        if any(r.outcome == Outcome.UNTESTED for r in results) or not results:
            conclusion = Conclusion.SCOPE_LIMITED
        elif findings:  # risk-accepted exceptions are still exceptions; they're just owned
            conclusion = Conclusion.EXCEPTIONS_NOTED
        else:
            conclusion = Conclusion.EFFECTIVE
        return cls(case_id=case_id, employee_id=employee_id, as_of=as_of, conclusion=conclusion, plan=plan,
                   identities=identities, test_results=results, findings=findings, decisions=decisions,
                   evidence_index=evidence)
