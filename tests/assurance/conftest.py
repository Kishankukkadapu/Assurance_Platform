from __future__ import annotations

from collections.abc import Callable

import pytest

from assurance.config import Settings
from assurance.contracts import HumanDecision, HumanDecisionRequest, TerminationEvent, Verdict
from assurance.persistence.checkpointer import open_persistence
from assurance.service import AssuranceService, CaseOutcome, build_service, seed_demo_memory
from assurance.tools.systems import TERMINATED_AT, MockSystems

Decide = Callable[[HumanDecisionRequest], HumanDecision]


def approve_all(req: HumanDecisionRequest) -> HumanDecision:
    return HumanDecision(request_id=req.request_id, verdict=req.options[0], decided_by="sec.lead")


def verdicts(**by_target: Verdict) -> Decide:
    """Pick a verdict per action target / identity account; default to the first option."""
    def decide(req: HumanDecisionRequest) -> HumanDecision:
        key = req.action.target if req.action else req.identity.account_id
        v = by_target.get(key)
        if v not in req.options:  # e.g. CONFIRM given for an account that also has a remediation request
            v = req.options[0]
        extra = {}
        if v == Verdict.ACCEPT_RISK:
            from datetime import timedelta
            extra = {"justification": "Batch job owner migrating it this sprint",
                     "risk_expires_at": TERMINATED_AT + timedelta(days=30)}
        return HumanDecision(request_id=req.request_id, verdict=v, decided_by="sec.lead", **extra)
    return decide


async def run_case(svc: AssuranceService, decide: Decide = approve_all, event_id: str = "evt_1",
                   asked: list[HumanDecisionRequest] | None = None) -> CaseOutcome:
    out = await svc.handle_termination(TerminationEvent(event_id=event_id, employee_id="emp_1042",
                                                        terminated_at=TERMINATED_AT))
    for _ in range(10):
        if out.status != "awaiting_human":
            break
        if asked is not None:
            asked.append(out.decision_request)
        out = await svc.submit_decision(out.case_id, decide(out.decision_request))
    else:
        raise AssertionError("case still waiting for a human after 10 decisions")
    return out


@pytest.fixture
async def persistence():
    async with open_persistence(None) as p:
        yield p


@pytest.fixture
def make_service(persistence):
    def make(*, systems: MockSystems | None = None) -> AssuranceService:
        return build_service(Settings(otel_exporter="none"), persistence, offline=True, systems=systems or MockSystems())
    return make


@pytest.fixture
async def seeded(persistence):
    await seed_demo_memory(persistence.memory)
    return persistence
