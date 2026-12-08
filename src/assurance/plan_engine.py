"""Deterministic plan operations: validate drafts, apply revisions, pick the next step.

The LLM proposes; this module disposes. Every rule here is something an LLM could get
wrong and that we never want to depend on it getting right.
"""

from __future__ import annotations

from .contracts import (
    TERMINAL,
    CaseInfo,
    HandoffResult,
    Plan,
    PlanDraft,
    PlanRevision,
    PlanRevisionDraft,
    PlanStep,
    RevisionOpKind,
    SpecialistName,
    StepDraft,
    StepStatus,
    System,
)

MAX_STEPS = 12
MAX_ATTEMPTS = 2


class PlanError(ValueError):
    pass


def _check_step(d: StepDraft, known_ids: list[str], case: CaseInfo) -> None:
    if d.step_id in known_ids:
        raise PlanError(f"duplicate step_id {d.step_id}")
    missing = [x for x in d.depends_on if x not in known_ids]
    if missing:  # only earlier steps -> the plan is always a DAG
        raise PlanError(f"{d.step_id} depends on unknown or later steps {missing}")
    outside = [s for s in d.systems if s not in case.systems]
    if outside:
        raise PlanError(f"{d.step_id} uses systems outside the case scope {outside}")


def plan_from_draft(draft: PlanDraft, case: CaseInfo) -> Plan:
    if not draft.steps:
        raise PlanError("plan has no steps")
    if len(draft.steps) > MAX_STEPS:
        raise PlanError(f"plan exceeds {MAX_STEPS} steps")
    ids: list[str] = []
    for d in draft.steps:
        _check_step(d, ids, case)
        ids.append(d.step_id)
    agents = [d.agent for d in draft.steps]
    if SpecialistName.EVIDENCE_COLLECTOR not in agents or SpecialistName.CONTROL_TESTER not in agents:
        raise PlanError("plan must collect evidence and test it")
    first_test = agents.index(SpecialistName.CONTROL_TESTER)
    if SpecialistName.EVIDENCE_COLLECTOR not in agents[:first_test]:
        raise PlanError("testing cannot start before any evidence collection")
    return Plan(case_id=case.case_id, goal=draft.goal,
                steps=[PlanStep(**d.model_dump()) for d in draft.steps])


def default_plan(case: CaseInfo) -> Plan:
    """Fallback when the planner's output is unusable. Also the reference shape of a good plan."""
    others = [s for s in case.systems if s not in (System.HR, System.TICKETING)]
    return plan_from_draft(PlanDraft(
        goal=f"Verify access for {case.employee_id} was removed within {case.sla_hours}h of termination "
             "and not used afterwards",
        rationale="fallback template",
        steps=[
            StepDraft(step_id="s1", agent=SpecialistName.EVIDENCE_COLLECTOR, depends_on=[],
                      systems=[System.HR, *others, System.TICKETING],
                      objective="Collect the HR record, every account in IdP/GitHub/AWS, and offboarding "
                                "tickets; link each account to the employee"),
            StepDraft(step_id="s2", agent=SpecialistName.CONTROL_TESTER, depends_on=["s1"], systems=others,
                      objective="Test timely removal and post-termination activity for each linked account, "
                                "and whether the offboarding ticket was accurate"),
            StepDraft(step_id="s3", agent=SpecialistName.REMEDIATION_COORDINATOR, depends_on=["s2"],
                      systems=others,
                      objective="Propose remediation for every open finding and open tracking tickets"),
        ]), case)


def _ancestors(step_id: str, by_id: dict[str, PlanStep]) -> set[str]:
    seen: set[str] = set()
    stack = list(by_id[step_id].depends_on)
    while stack:
        d = stack.pop()
        if d not in seen:
            seen.add(d)
            stack.extend(by_id[d].depends_on)
    return seen


def _wait_for_added(steps: list[PlanStep], added: list[str], trigger_step_id: str, changes: list[str]) -> list[PlanStep]:
    """Downstream pending work waits for replanned work.

    Example: s2 (test) asks for more evidence; the revision adds s4 (collect) + s5 (re-test).
    s3 (remediate) depended on s2, so it now also waits for s4 and s5 - otherwise it would
    remediate from incomplete findings.
    """
    by_id = {s.step_id: s for s in steps}
    out = []
    for s in steps:
        if (s.status == StepStatus.PENDING and s.step_id not in added
                and trigger_step_id in ({*_ancestors(s.step_id, by_id)} | set(s.depends_on))):
            # Skip any added step that itself waits on s (would create a cycle).
            extra = [a for a in added if s.step_id not in _ancestors(a, by_id) and a not in s.depends_on]
            if extra:
                s = s.model_copy(update={"depends_on": [*s.depends_on, *extra]})
                by_id[s.step_id] = s
                changes.append(f"{s.step_id} now also waits for {', '.join(extra)}")
        out.append(s)
    return out


def apply_revision(plan: Plan, draft: PlanRevisionDraft, case: CaseInfo, *,
                   trigger_handoff_id: str | None, trigger_step_id: str | None = None,
                   by_guardrail: bool = False) -> Plan:
    """Validate every op first, then apply all or nothing."""
    steps = list(plan.steps)
    ids = [s.step_id for s in steps]
    changes: list[str] = []
    for op in draft.ops:
        if op.op == RevisionOpKind.ADD_STEP:
            if op.new_step is None or op.new_step.step_id != op.step_id:
                raise PlanError("add_step needs new_step with the same step_id")
            if len(steps) >= MAX_STEPS:
                raise PlanError(f"plan would exceed {MAX_STEPS} steps")
            _check_step(op.new_step, ids, case)
            steps.append(PlanStep(**op.new_step.model_dump(), added_in_version=plan.version + 1))
            ids.append(op.step_id)
            changes.append(f"add {op.step_id} ({op.new_step.agent.value}): {op.new_step.objective}")
            continue
        idx = next((i for i, s in enumerate(steps) if s.step_id == op.step_id), None)
        if idx is None:
            raise PlanError(f"unknown step {op.step_id}")
        s = steps[idx]
        if op.op == RevisionOpKind.RETRY_STEP:
            if s.attempts >= MAX_ATTEMPTS:
                raise PlanError(f"{s.step_id} already attempted {s.attempts} times")
            steps[idx] = s.model_copy(update={"status": StepStatus.PENDING, "note": op.reason})
            changes.append(f"retry {s.step_id}: {op.reason}")
        elif op.op == RevisionOpKind.SKIP_STEP:
            if s.status in TERMINAL:
                raise PlanError(f"{s.step_id} already finished")
            steps[idx] = s.model_copy(update={"status": StepStatus.SKIPPED, "note": op.reason})
            changes.append(f"skip {s.step_id}: {op.reason}")
    if not changes:
        return plan
    added = [op.step_id for op in draft.ops if op.op == RevisionOpKind.ADD_STEP]
    if added and trigger_step_id:
        steps = _wait_for_added(steps, added, trigger_step_id, changes)
    version = plan.version + 1
    return plan.model_copy(update={
        "version": version, "steps": steps,
        "revisions": [*plan.revisions, PlanRevision(version=version, reason=draft.rationale, changes=changes,
                                                    trigger_handoff_id=trigger_handoff_id,
                                                    by_guardrail=by_guardrail)]})


def fallback_revision(plan: Plan, result: HandoffResult) -> PlanRevisionDraft:
    """Deterministic replanning used when the LLM's revision is missing or invalid."""
    from .contracts import RevisionOp  # noqa: PLC0415

    n = len(plan.steps)

    def collect_then_retest(systems: list[System], objective: str, reason: str) -> list[RevisionOp]:
        c_id, t_id = f"s{n + 1}", f"s{n + 2}"
        return [
            RevisionOp(op=RevisionOpKind.ADD_STEP, step_id=c_id, reason=reason,
                       new_step=StepDraft(step_id=c_id, agent=SpecialistName.EVIDENCE_COLLECTOR, systems=systems,
                                          depends_on=[result.step_id], objective=objective)),
            RevisionOp(op=RevisionOpKind.ADD_STEP, step_id=t_id, reason="re-test with the new evidence",
                       new_step=StepDraft(step_id=t_id, agent=SpecialistName.CONTROL_TESTER, systems=systems,
                                          depends_on=[c_id], objective="Re-test using the newly collected evidence")),
        ]

    if result.evidence_requests:
        systems = sorted({r.system for r in result.evidence_requests})
        need = "; ".join(r.need for r in result.evidence_requests)
        return PlanRevisionDraft(ops=collect_then_retest(systems, f"Collect: {need}", "tester requested evidence"),
                                 rationale="fallback: collect requested evidence, then re-test")
    already_retried = any(s.objective.startswith(RETRY_PREFIX) for s in plan.steps)
    if result.blocked_systems and not already_retried:
        return PlanRevisionDraft(
            ops=collect_then_retest(list(result.blocked_systems), f"{RETRY_PREFIX} {sorted(result.blocked_systems)}",
                                    "system unavailable"),
            rationale="fallback: retry unavailable systems once, then re-test")
    return PlanRevisionDraft(ops=[], rationale="fallback: nothing to change; untested items stay a scope limitation")


RETRY_PREFIX = "Retry collection from systems that were unavailable:"


def next_ready_step(plan: Plan) -> PlanStep | None:
    done = {s.step_id for s in plan.steps if s.status in TERMINAL}
    for s in plan.steps:
        if s.status == StepStatus.PENDING and all(d in done for d in s.depends_on):
            return s
    return None
