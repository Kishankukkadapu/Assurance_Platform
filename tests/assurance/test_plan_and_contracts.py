"""Unit tests: the rules code enforces so we never depend on the model getting them right."""

from __future__ import annotations

from datetime import timedelta

import pytest
from pydantic import ValidationError

from assurance import plan_engine as pe
from assurance.contracts import (
    AgentName,
    CaseInfo,
    ControlRule,
    ControlTestResult,
    EvidenceRecord,
    HandoffResult,
    HandoffStatus,
    HumanDecision,
    IdentityLink,
    IdentityLinkFact,
    LinkSource,
    MemoryItem,
    Outcome,
    PlanDraft,
    PlanRevisionDraft,
    Provenance,
    RevisionOp,
    RevisionOpKind,
    SpecialistName,
    StepDraft,
    StepStatus,
    System,
    Verdict,
)
from assurance.tools.systems import AS_OF, TERMINATED_AT

C, T, R = SpecialistName.EVIDENCE_COLLECTOR, SpecialistName.CONTROL_TESTER, SpecialistName.REMEDIATION_COORDINATOR


@pytest.fixture
def case() -> CaseInfo:
    return CaseInfo(case_id="case_t", employee_id="emp_1042", terminated_at=TERMINATED_AT, as_of=AS_OF,
                    trigger_event_id="evt_t")


def step(i, agent, deps=(), systems=(System.AWS,)):
    return StepDraft(step_id=i, agent=agent, depends_on=list(deps), systems=list(systems), objective=f"do {i}")


def draft(*steps):
    return PlanDraft(goal="g", rationale="r", steps=list(steps))


# ------------------------------------------------------------------ plan validation
def test_valid_plan(case):
    plan = pe.plan_from_draft(draft(step("s1", C), step("s2", T, ["s1"])), case)
    assert plan.version == 1 and pe.next_ready_step(plan).step_id == "s1"


@pytest.mark.parametrize("steps, message", [
    ([step("s1", T)], "collect evidence and test"),
    ([step("s1", T), step("s2", C)], "collect evidence and test"),
    ([step("s1", C), step("s2", T, ["s3"])], "unknown or later"),
    ([step("s1", C), step("s1", T)], "duplicate"),
])
def test_invalid_plans(case, steps, message):
    with pytest.raises(pe.PlanError, match=message.split()[0]):
        pe.plan_from_draft(draft(*steps), case)


def test_testing_before_collection_is_rejected(case):
    with pytest.raises(pe.PlanError, match="before any evidence"):
        pe.plan_from_draft(draft(step("s1", R), step("s2", T), step("s3", C)), case)


def test_system_outside_scope(case):
    narrow = case.model_copy(update={"systems": [System.HR, System.IDP]})
    with pytest.raises(pe.PlanError, match="outside the case scope"):
        pe.plan_from_draft(draft(step("s1", C), step("s2", T, ["s1"], [System.AWS])), narrow)


def test_next_ready_step_respects_dependencies(case):
    plan = pe.default_plan(case)
    plan = plan.replace_step(plan.step("s1").model_copy(update={"status": StepStatus.RUNNING}))
    assert pe.next_ready_step(plan) is None
    plan = plan.replace_step(plan.step("s1").model_copy(update={"status": StepStatus.DONE}))
    assert pe.next_ready_step(plan).step_id == "s2"


# ------------------------------------------------------------------ revisions
def _done(plan, *ids):
    for i in ids:
        plan = plan.replace_step(plan.step(i).model_copy(update={"status": StepStatus.DONE, "attempts": 1}))
    return plan


def test_added_steps_make_downstream_wait(case):
    plan = _done(pe.default_plan(case), "s1", "s2")
    rev = PlanRevisionDraft(rationale="need activity", ops=[
        RevisionOp(op=RevisionOpKind.ADD_STEP, step_id="s4", reason="x", new_step=step("s4", C, ["s2"])),
        RevisionOp(op=RevisionOpKind.ADD_STEP, step_id="s5", reason="x", new_step=step("s5", T, ["s4"]))])
    new = pe.apply_revision(plan, rev, case, trigger_handoff_id="ho_1", trigger_step_id="s2")
    assert new.version == 2 and plan.version == 1  # immutable: the old version is untouched
    assert set(new.step("s3").depends_on) == {"s2", "s4", "s5"}
    assert new.revisions[-1].trigger_handoff_id == "ho_1"
    assert pe.next_ready_step(new).step_id == "s4"


def test_revision_is_all_or_nothing(case):
    plan = _done(pe.default_plan(case), "s1")
    bad = PlanRevisionDraft(rationale="r", ops=[
        RevisionOp(op=RevisionOpKind.ADD_STEP, step_id="s4", reason="x", new_step=step("s4", C, ["s1"])),
        RevisionOp(op=RevisionOpKind.SKIP_STEP, step_id="s1", reason="already done -> invalid", new_step=None)])
    with pytest.raises(pe.PlanError):
        pe.apply_revision(plan, bad, case, trigger_handoff_id=None)
    assert len(plan.steps) == 3


def test_retry_limit(case):
    plan = pe.default_plan(case)
    plan = plan.replace_step(plan.step("s1").model_copy(update={"status": StepStatus.FAILED,
                                                                "attempts": pe.MAX_ATTEMPTS}))
    retry = PlanRevisionDraft(rationale="r", ops=[RevisionOp(op=RevisionOpKind.RETRY_STEP, step_id="s1",
                                                             reason="again", new_step=None)])
    with pytest.raises(pe.PlanError, match="already attempted"):
        pe.apply_revision(plan, retry, case, trigger_handoff_id=None)


def _result(**kw) -> HandoffResult:
    base = dict(handoff_id="ho_1", run_id="run_1", step_id="s2", agent=T, summary="s")
    return HandoffResult(**{**base, **kw})


def test_fallback_revision_for_evidence_request_and_blocked_system(case):
    plan = _done(pe.default_plan(case), "s1", "s2")
    from assurance.contracts import EvidenceRequest

    ev = _result(status=HandoffStatus.NEEDS_EVIDENCE,
                 evidence_requests=[EvidenceRequest(system=System.AWS, need="key activity", reason="r")])
    ops = pe.fallback_revision(plan, ev).ops
    assert [(o.op, o.new_step.agent) for o in ops] == [(RevisionOpKind.ADD_STEP, C), (RevisionOpKind.ADD_STEP, T)]

    blocked = _result(status=HandoffStatus.COMPLETED, blocked_systems=[System.AWS])
    once = pe.apply_revision(plan, pe.fallback_revision(plan, blocked), case, trigger_handoff_id="ho_1",
                             trigger_step_id="s2", by_guardrail=True)
    assert once.revisions[-1].by_guardrail
    assert pe.fallback_revision(once, blocked).ops == []  # retried once already -> scope limitation


# ------------------------------------------------------------------ contracts
def test_evidence_hash_detects_tampering():
    rec = EvidenceRecord.capture(case_id="c", system=System.AWS, query="q", snapshot={"a": 1}, summary="s",
                                 collected_by=AgentName.EVIDENCE_COLLECTOR, run_id="r")
    assert rec.verify()
    assert not rec.model_copy(update={"snapshot": {"a": 2}}).verify()


def test_identity_link_must_cite_something():
    with pytest.raises(ValidationError):
        IdentityLink(employee_id="e", system=System.AWS, account_id="x", matched_on=["name"], source=LinkSource.RULE,
                     evidence_id=None)


def test_result_needs_evidence_unless_untested():
    with pytest.raises(ValidationError):
        ControlTestResult(test_id="t", rule=ControlRule.ACCESS_REMOVED_WITHIN_SLA, system=System.AWS,
                          account_id="x", outcome=Outcome.PASS, rationale="r", evidence_ids=[])


def test_handoff_status_must_match_payload():
    with pytest.raises(ValidationError, match="needs_evidence"):
        _result(status=HandoffStatus.NEEDS_EVIDENCE)
    with pytest.raises(ValidationError, match="failed"):
        _result(status=HandoffStatus.FAILED)


def test_accept_risk_requires_justification_and_expiry():
    with pytest.raises(ValidationError):
        HumanDecision(request_id="h", verdict=Verdict.ACCEPT_RISK, decided_by="x")
    HumanDecision(request_id="h", verdict=Verdict.ACCEPT_RISK, decided_by="x", justification="j",
                  risk_expires_at=AS_OF + timedelta(days=30))


def test_memory_validity_is_evaluated_as_of_the_case():
    m = MemoryItem(subject="emp_1042", system=System.AWS, account_id="x", fact=IdentityLinkFact(),
                   provenance=Provenance(source="human_decision", decided_by="x", case_id="c"),
                   valid_from=AS_OF - timedelta(days=90), valid_until=AS_OF - timedelta(days=30))
    assert m.is_valid(AS_OF - timedelta(days=60))
    assert not m.is_valid(AS_OF)
