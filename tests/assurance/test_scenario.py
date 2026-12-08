"""End-to-end leaver checks with the scripted model. Everything but the model is real code."""

from __future__ import annotations

from assurance.contracts import (
    CHECKPOINT_TYPES,
    TerminationEvent,
    Conclusion,
    DecisionKind,
    EventType,
    FindingStatus,
    HumanDecision,
    LinkSource,
    MemoryKind,
    Outcome,
    StepStatus,
    Verdict,
)
from assurance.persistence.checkpointer import serializer
from assurance.tools.systems import AS_OF, TERMINATED_AT, MockSystems

from .conftest import run_case, verdicts


def _by_test(report):
    return {r.test_id: r.outcome for r in report.test_results}


async def test_full_leaver_check(seeded, make_service):
    systems = MockSystems()
    svc = make_service(systems=systems)
    asked = []
    out = await run_case(svc, asked=asked)
    r = out.report

    assert out.status == "closed"
    assert r.conclusion == Conclusion.EXCEPTIONS_NOTED
    assert r.as_of == AS_OF

    # Plan: v1 by the supervisor, v2 added collect + re-test, and remediation waited for them.
    assert r.plan.version == 2
    assert [s.step_id for s in r.plan.steps] == ["s1", "s2", "s3", "s4", "s5"]
    assert all(s.status == StepStatus.DONE for s in r.plan.steps)
    assert set(r.plan.step("s3").depends_on) >= {"s4", "s5"}
    order = [e.step_id for e in await svc.events(out.case_id) if e.type == EventType.STEP_DISPATCHED]
    assert order == ["s1", "s2", "s4", "s5", "s3"]

    # Identity: GitHub linked from memory (the human confirmed it last quarter), the rest by rule.
    links = {i.key: i for i in r.identities}
    assert links[("github", "jsmith-dev")].source == LinkSource.MEMORY
    assert links[("github", "jsmith-dev")].memory_id == "mem_q3_github_link"
    assert links[("aws", "jane.smith")].source == LinkSource.RULE
    assert ("github", "jsmyth") not in links  # the other Jane is not swept in

    t = _by_test(r)
    assert t["access_removed_within_sla:idp:jane.smith@northwind.test"] == Outcome.PASS
    assert t["no_activity_after_termination:aws:jane.smith"] == Outcome.EXCEPTION
    assert t["offboarding_ticket_accurate:ticketing:OPS-881"] == Outcome.EXCEPTION
    # The expired AWS exception was ignored: the exception result does not rely on it.
    assert all(x.exception_memory_id is None for x in r.test_results)

    # Flaky AWS API: first call failed, the collector retried within its run.
    assert systems.calls.count("aws.activity:AKIAEXAMPLEJS01") == 2

    # Human-in-the-loop: two approvals, executed afterwards, with post-fix evidence.
    assert [q.kind for q in asked] == [DecisionKind.REMEDIATION_APPROVAL] * 2
    remediated = [f for f in r.findings if f.status == FindingStatus.REMEDIATED]
    assert {f.account_id for f in remediated} == {"jsmith-dev", "jane.smith"}
    assert all(f.remediation_evidence_id for f in remediated)
    assert not any(m["login"] == "jsmith-dev" for m in systems.github)
    assert systems.aws[0]["access_keys"][0]["status"] == "Inactive"
    assert all(f.ticket_id for f in r.findings)

    # Every cited evidence id resolves to a hash-verified record.
    for f in r.findings:
        for eid in f.evidence_ids:
            rec = await seeded.cases.get_evidence(eid)
            assert rec is not None and rec.verify()


async def test_expired_exception_is_reported_as_ignored(seeded, make_service):
    svc = make_service()
    out = await run_case(svc)
    recalls = [e for e in await svc.events(out.case_id) if e.type == EventType.MEMORY_RECALLED]
    assert any("mem_aws_migration_exception" in " ".join(e.payload.get("ignored", [])) for e in recalls)


async def test_duplicate_event_does_not_open_a_second_case(seeded, make_service):
    svc = make_service()
    first = await run_case(svc)
    again = await run_case(svc)
    assert again.case_id == first.case_id and again.status == "closed"
    opened = [e for e in await svc.events(first.case_id) if e.type == EventType.CASE_OPENED]
    assert len(opened) == 1


async def test_identity_confirmation_becomes_memory_and_is_reused(persistence, make_service):
    # No memory: GitHub "J Smith" is only a probable match -> ask a human.
    asked = []
    out = await run_case(make_service(), decide=verdicts(**{"jsmith-dev": Verdict.CONFIRM}), asked=asked)
    assert asked[0].kind == DecisionKind.IDENTITY_CONFIRMATION
    assert asked[0].identity.account_id == "jsmith-dev"
    links = {i.key: i for i in out.report.identities}
    assert links[("github", "jsmith-dev")].source == LinkSource.HUMAN

    recall = await persistence.memory.recall("emp_1042", as_of=AS_OF, kind=MemoryKind.IDENTITY_LINK)
    [mem] = recall.valid
    assert (mem.account_id, mem.provenance.decided_by) == ("jsmith-dev", "sec.lead")

    # Next case for the same person: the link comes from memory, nobody is asked again.
    asked2 = []
    out2 = await run_case(make_service(), event_id="evt_2", asked=asked2)
    assert all(q.kind != DecisionKind.IDENTITY_CONFIRMATION for q in asked2)
    links2 = {i.key: i for i in out2.report.identities}
    assert links2[("github", "jsmith-dev")].memory_id == mem.memory_id


async def test_denied_identity_is_not_tested(persistence, make_service):
    out = await run_case(make_service(), decide=verdicts(**{"jsmith-dev": Verdict.DENY}))
    assert ("github", "jsmith-dev") not in {i.key for i in out.report.identities}
    assert not any(r.system.value == "github" for r in out.report.test_results)


async def test_accept_risk_is_time_bound_memory(seeded, make_service):
    svc = make_service()
    out = await run_case(svc, decide=verdicts(AKIAEXAMPLEJS01=Verdict.ACCEPT_RISK))
    aws = [f for f in out.report.findings if f.account_id == "jane.smith"]
    assert aws and all(f.status == FindingStatus.RISK_ACCEPTED for f in aws)
    mem = await seeded.memory.get(aws[0].accepted_exception_memory_id)
    assert mem.kind == MemoryKind.ACCEPTED_EXCEPTION and mem.valid_until is not None
    assert mem.provenance.case_id == out.case_id
    assert out.report.conclusion == Conclusion.EXCEPTIONS_NOTED  # accepted risk is still an exception


async def test_rejected_remediation_changes_nothing(seeded, make_service):
    systems = MockSystems()
    out = await run_case(make_service(systems=systems),
                         decide=lambda q: HumanDecision(request_id=q.request_id, verdict=Verdict.REJECT,
                                                        decided_by="sec.lead"))
    assert all(f.status == FindingStatus.OPEN for f in out.report.findings)
    assert any(m["login"] == "jsmith-dev" for m in systems.github)
    assert not any(e.type == EventType.ACTION_EXECUTED for e in await make_service().events(out.case_id))


async def test_unreachable_system_limits_scope(seeded, make_service):
    out = await run_case(make_service(systems=MockSystems(aws_activity_failures=99)))
    r = out.report
    assert r.conclusion == Conclusion.SCOPE_LIMITED
    assert _by_test(r)["no_activity_after_termination:aws:jane.smith"] == Outcome.UNTESTED
    assert r.plan.step("s4").status == StepStatus.DONE  # reported blocked_systems, did not crash


async def test_invalid_human_decision_is_asked_again(seeded, make_service):
    svc = make_service()
    out = await svc.handle_termination(TerminationEvent(event_id="evt_x", employee_id="emp_1042",
                                                        terminated_at=TERMINATED_AT))
    req = out.decision_request
    bad = HumanDecision(request_id=req.request_id, verdict=Verdict.CONFIRM, decided_by="x")  # wrong kind
    again = await svc.submit_decision(out.case_id, bad)
    assert again.status == "awaiting_human" and again.decision_request.request_id == req.request_id
    guard = [e for e in await svc.events(out.case_id) if e.type == EventType.GUARDRAIL]
    assert guard and guard[-1].payload["rule"] == "invalid_human_decision"


async def test_planner_failure_falls_back_to_default_plan(seeded, make_service, monkeypatch):
    from assurance import scripted

    monkeypatch.setattr(scripted, "scripted_plan", lambda prompt: None)  # model returns nothing usable
    svc = make_service()
    out = await run_case(svc)
    guard = [e for e in await svc.events(out.case_id) if e.type == EventType.GUARDRAIL]
    assert guard[0].payload["rule"] == "no_plan"
    assert out.report.plan.steps[0].objective.startswith("Collect the HR record")
    assert out.status == "closed"


async def test_checkpoint_round_trip_of_contracts(seeded, make_service):
    svc = make_service()
    out = await run_case(svc)
    state = await svc.state(out.case_id)
    serde = serializer()
    for key in ("plan", "report", "findings", "handoffs"):
        restored = serde.loads_typed(serde.dumps_typed(state[key]))
        assert restored == state[key]
    assert len(CHECKPOINT_TYPES) >= 30
