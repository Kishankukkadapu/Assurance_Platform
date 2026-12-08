"""The case graph: Supervisor + Evidence Collector + Control Tester + Remediation Coordinator.

    START -> intake -> supervisor --dispatch next ready step--> evidence_collector
                         ^  |                                   control_tester
                         |  |                                   remediation_coordinator
                         |  +--plan finished--> finalize -> END         |
                         |                                              |
                         +----------- HandoffResult --------------------+
                         |                                              | human requests
                         |                                  human_review (interrupt; one per request)
                         |                                     |                    |
                         +------------ execute_actions <-------+ approved           +--> supervisor

- The supervisor LLM writes the plan once and revises it when a result calls for it
  (evidence requested, system blocked, step failed). Picking the next step is code.
- Specialists exchange work only through typed HandoffRequest/HandoffResult.
- human_review pauses the graph (LangGraph interrupt); the checkpointer holds the case for
  as long as the human takes. Decisions may write long-term memory.
- execute_actions is the only node that changes a source system.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import anthropic
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from . import plan_engine as pe
from .agents.llm import LLMGateway
from .agents.registry import CARDS
from .agents.specialist import SpecialistRunner
from .agents.supervisor import (
    PLAN_SYSTEM,
    REVISE_SYSTEM,
    render_plan_prompt,
    render_revise_prompt,
)
from .config import Settings
from .contracts import (
    AcceptedExceptionFact,
    AgentName,
    CaseReport,
    DecisionKind,
    EventType,
    EvidenceRecord,
    Finding,
    FindingStatus,
    HandoffRecord,
    HandoffRequest,
    HandoffResult,
    HandoffStatus,
    HumanDecision,
    HumanDecisionRequest,
    IdentityLinkFact,
    LinkSource,
    MemoryItem,
    Plan,
    PlanDraft,
    PlanRevisionDraft,
    PriorFindingFact,
    Provenance,
    RemediationKind,
    SpecialistName,
    StepStatus,
    Verdict,
)
from .observability.recorder import Recorder
from .observability.tracing import set_attrs, span
from .state import CaseState

log = logging.getLogger("assurance.graph")


@dataclass
class Deps:
    settings: Settings
    llm: LLMGateway
    tools: Any  # ToolRegistry
    systems: Any  # MockSystems / real clients
    cases: Any  # CaseStore
    memory: Any  # MemoryStore
    recorder: Recorder


def _progress(agent: AgentName):
    try:
        write = get_stream_writer()
    except Exception:
        return lambda text: None
    return lambda text: write({"agent": agent.value, "text": text})


def _plan_summary(plan: Plan) -> list[str]:
    return [f"{s.step_id} [{s.status.value}] {s.agent.value}: {s.objective}"
            + (f" (after {','.join(s.depends_on)})" if s.depends_on else "") for s in plan.steps]


def build_graph(deps: Deps, checkpointer: BaseCheckpointSaver | None = None):
    s, rec = deps.settings, deps.recorder
    runners = {name: SpecialistRunner(CARDS[name], deps.llm, deps.tools, systems=deps.systems, cases=deps.cases,
                                      memory=deps.memory, recorder=rec, settings=s)
               for name in SpecialistName}

    # ------------------------------------------------------------------ intake
    async def intake(state: CaseState) -> dict:
        case = state["case"]
        await deps.cases.open_case(case)
        await rec.emit(EventType.CASE_OPENED, case.case_id, agent=AgentName.SYSTEM, payload={
            "kind": case.kind.value, "employee_id": case.employee_id,
            "terminated_at": case.terminated_at.isoformat(), "as_of": case.as_of.isoformat(),
            "trigger_event_id": case.trigger_event_id})
        return {"plan": None, "dispatch_count": 0, "revision_count": 0, "handoffs": [], "pending_requests": [],
                "approved_actions": [], "last_result": None, "active_request": None, "report": None}

    # -------------------------------------------------------------- supervisor
    async def make_plan(state: CaseState) -> Plan:
        case = state["case"]
        recall = await deps.memory.recall(case.employee_id, as_of=case.as_of)
        await rec.emit(EventType.MEMORY_RECALLED, case.case_id, agent=AgentName.SUPERVISOR, payload={
            "purpose": "planning", "valid": [m.memory_id for m in recall.valid], "ignored": recall.describe_ignored()})
        draft, guard = None, None
        try:
            draft = await deps.llm.structured(purpose="plan", system=PLAN_SYSTEM, prompt=render_plan_prompt(case, recall),
                                              output_type=PlanDraft, case_id=case.case_id)
        except anthropic.APIError as e:
            log.warning("planner error: %s", e)
        try:
            plan = pe.plan_from_draft(draft, case) if draft else None
        except pe.PlanError as e:
            guard, plan = f"invalid_plan: {e}", None
        if plan is None:
            guard = guard or "no_plan"
            plan = pe.default_plan(case)
            await rec.emit(EventType.GUARDRAIL, case.case_id, agent=AgentName.SUPERVISOR,
                           payload={"rule": guard, "action": "used default plan"})
        await deps.cases.save_plan(plan)
        await rec.emit(EventType.PLAN_CREATED, case.case_id, agent=AgentName.SUPERVISOR, payload={
            "plan_id": plan.plan_id, "version": plan.version, "goal": plan.goal, "steps": _plan_summary(plan),
            "rationale": draft.rationale if draft and not guard else "default plan", "fallback": guard is not None})
        return plan

    async def revise_plan(state: CaseState, plan: Plan, result: HandoffResult) -> Plan:
        case = state["case"]
        draft, guard = None, None
        try:
            draft = await deps.llm.structured(purpose="revise", system=REVISE_SYSTEM,
                                              prompt=render_revise_prompt(case, plan, result),
                                              output_type=PlanRevisionDraft, case_id=case.case_id)
        except anthropic.APIError as e:
            log.warning("reviser error: %s", e)
        new = None
        if draft is not None:
            try:
                new = pe.apply_revision(plan, draft, case, trigger_handoff_id=result.handoff_id,
                                        trigger_step_id=result.step_id)
            except pe.PlanError as e:
                guard = f"invalid_revision: {e}"
        else:
            guard = "no_revision"
        if guard:
            fb = pe.fallback_revision(plan, result)
            try:
                new = pe.apply_revision(plan, fb, case, trigger_handoff_id=result.handoff_id,
                                        trigger_step_id=result.step_id, by_guardrail=True)
            except pe.PlanError:
                new = plan
            await rec.emit(EventType.GUARDRAIL, case.case_id, agent=AgentName.SUPERVISOR,
                           payload={"rule": guard, "action": "applied fallback revision"})
        if new.version != plan.version:
            await deps.cases.save_plan(new)
            r = new.revisions[-1]
            await rec.emit(EventType.PLAN_REVISED, case.case_id, agent=AgentName.SUPERVISOR,
                           handoff_id=result.handoff_id, step_id=result.step_id, payload={
                               "from_version": plan.version, "to_version": new.version, "reason": r.reason,
                               "changes": r.changes, "by_guardrail": r.by_guardrail})
        return new

    async def supervisor(state: CaseState) -> Command:
        case = state["case"]
        plan, last = state.get("plan"), state.get("last_result")
        revisions, dispatches = state.get("revision_count", 0), state.get("dispatch_count", 0)
        with span("agent.supervisor", **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "supervisor",
                                         "assurance.case_id": case.case_id}) as sp:
            if plan is None:
                plan = await make_plan(state)
            elif last is not None and last.needs_replan:
                if revisions >= s.max_revisions:
                    await rec.emit(EventType.GUARDRAIL, case.case_id, agent=AgentName.SUPERVISOR,
                                   payload={"rule": "max_revisions", "action": "continue without revising"})
                else:
                    plan = await revise_plan(state, plan, last)
                    revisions += 1

            step = pe.next_ready_step(plan)
            if step is not None and dispatches >= s.max_dispatches:
                await rec.emit(EventType.GUARDRAIL, case.case_id, agent=AgentName.SUPERVISOR,
                               payload={"rule": "max_dispatches", "action": "skip remaining steps"})
                step = None
            if step is None:
                for p in [x for x in plan.steps if x.status == StepStatus.PENDING]:
                    plan = plan.replace_step(p.model_copy(update={"status": StepStatus.SKIPPED,
                                                                  "note": "never became ready"}))
                await deps.cases.save_plan(plan)
                set_attrs(sp, **{"assurance.action": "finalize", "assurance.plan_version": plan.version})
                return Command(goto="finalize", update={"plan": plan, "last_result": None,
                                                        "revision_count": revisions})

            req = HandoffRequest(case=case, step_id=step.step_id, plan_version=plan.version, to_agent=step.agent,
                                 objective=step.objective, systems=step.systems,
                                 evidence=state.get("evidence", []), identities=state.get("identities", []),
                                 test_results=state.get("test_results", []), findings=state.get("findings", []))
            plan = plan.replace_step(step.model_copy(update={
                "status": StepStatus.RUNNING, "attempts": step.attempts + 1,
                "handoff_ids": [*step.handoff_ids, req.handoff_id]}))
            await deps.cases.save_plan(plan)
            await deps.cases.handoff_started(req)
            await rec.emit(EventType.STEP_DISPATCHED, case.case_id, agent=AgentName.SUPERVISOR, step_id=step.step_id,
                           handoff_id=req.handoff_id, payload={
                               "to_agent": step.agent.value, "objective": step.objective, "plan_version": plan.version,
                               "evidence_in": len(req.evidence), "findings_in": len(req.findings)})
            set_attrs(sp, **{"assurance.action": "dispatch", "assurance.step_id": step.step_id,
                             "assurance.to_agent": step.agent.value, "assurance.plan_version": plan.version})
            return Command(goto=step.agent.value, update={
                "plan": plan, "active_request": req, "last_result": None,
                "dispatch_count": dispatches + 1, "revision_count": revisions})

    # ------------------------------------------------------------- specialists
    def make_specialist(name: SpecialistName):
        runner, agent = runners[name], AgentName(name.value)

        async def specialist(state: CaseState) -> Command:
            req: HandoffRequest = state["active_request"]
            case = state["case"]
            with span(f"agent.{name.value}", **{"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": name.value,
                                                "assurance.step_id": req.step_id,
                                                "assurance.handoff_id": req.handoff_id}) as sp:
                result, run = await runner.run(req, _progress(agent))
                set_attrs(sp, **{"assurance.status": result.status.value, "assurance.run_id": run.run_id,
                                 "assurance.iterations": run.iterations})
            await deps.cases.save_run(run)
            await deps.cases.handoff_completed(result)
            await rec.emit(EventType.HANDOFF_COMPLETED, case.case_id, agent=agent, step_id=req.step_id,
                           handoff_id=req.handoff_id, run_id=run.run_id, payload={
                               "status": result.status.value, "summary": result.summary,
                               "evidence": len(result.evidence), "links": len(result.identities),
                               "results": len(result.test_results), "findings": len(result.findings),
                               "evidence_requests": [r.model_dump(mode="json") for r in result.evidence_requests],
                               "blocked_systems": [x.value for x in result.blocked_systems],
                               "human_requests": len(result.human_requests),
                               "tokens_in": run.input_tokens, "tokens_out": run.output_tokens})
            plan = state["plan"]
            step = plan.step(req.step_id)
            plan = plan.replace_step(step.model_copy(update={
                "status": StepStatus.FAILED if result.status == HandoffStatus.FAILED else StepStatus.DONE,
                "note": result.summary[:300]}))
            await deps.cases.save_plan(plan)

            update: dict[str, Any] = {
                "plan": plan, "last_result": result, "active_request": None,
                "handoffs": [*state.get("handoffs", []), HandoffRecord(request=req, result=result)],
                "evidence": result.evidence, "identities": result.identities,
                "test_results": result.test_results, "findings": result.findings}
            if result.human_requests:
                for r in result.human_requests:
                    await deps.cases.decision_requested(r)
                    await rec.emit(EventType.HUMAN_DECISION_REQUESTED, case.case_id, agent=agent,
                                   step_id=req.step_id, handoff_id=req.handoff_id,
                                   payload={"request_id": r.request_id, "kind": r.kind.value, "question": r.question})
                update["pending_requests"] = [*state.get("pending_requests", []), *result.human_requests]
                return Command(goto="human_review", update=update)
            return Command(goto="supervisor", update=update)

        specialist.__name__ = f"{name.value}_node"
        return specialist

    # ------------------------------------------------------------ human review
    async def human_review(state: CaseState) -> Command:
        case = state["case"]
        pending: list[HumanDecisionRequest] = state["pending_requests"]
        req = pending[0]
        # Pauses here until resumed with Command(resume=<HumanDecision>). The node re-runs from the top on
        # resume, so nothing above this line may have side effects.
        raw = interrupt(req.model_dump(mode="json"))
        try:
            decision = HumanDecision.model_validate(raw)
            if decision.request_id != req.request_id or decision.verdict not in req.options:
                raise ValueError(f"expected request {req.request_id} with one of {[o.value for o in req.options]}")
        except (ValidationError, ValueError) as e:
            await rec.emit(EventType.GUARDRAIL, case.case_id, agent=AgentName.SYSTEM,
                           payload={"rule": "invalid_human_decision", "error": str(e)[:300], "action": "ask again"})
            return Command(goto="human_review")

        update: dict[str, Any] = {"decisions": [decision], "pending_requests": pending[1:]}
        provenance = Provenance(source="human_decision", decided_by=decision.decided_by, case_id=case.case_id,
                                decided_at=decision.decided_at, evidence_ids=req.evidence_ids,
                                decision_request_id=req.request_id)
        memory: MemoryItem | None = None
        findings: list[Finding] = []
        approved = list(state.get("approved_actions", []))

        if req.kind == DecisionKind.IDENTITY_CONFIRMATION and decision.verdict == Verdict.CONFIRM:
            link = req.identity.model_copy(update={"source": LinkSource.HUMAN})
            update["identities"] = [link]
            memory = MemoryItem(memory_id=f"mem_{req.request_id}", subject=case.employee_id, system=link.system,
                                account_id=link.account_id, provenance=provenance, valid_from=case.as_of,
                                fact=IdentityLinkFact(note=decision.justification or ""))
        elif req.kind == DecisionKind.REMEDIATION_APPROVAL:
            current = {f.finding_id: f for f in state.get("findings", [])}
            targets = [current[fid] for fid in req.action.finding_ids if fid in current]
            if decision.verdict == Verdict.APPROVE:
                approved.append(req.action)
                findings = [f.model_copy(update={"status": FindingStatus.REMEDIATION_APPROVED}) for f in targets]
            elif decision.verdict == Verdict.ACCEPT_RISK:
                memory = MemoryItem(memory_id=f"mem_{req.request_id}", subject=case.employee_id,
                                    system=req.action.system, account_id=req.action.account_id,
                                    provenance=provenance, valid_from=case.as_of, valid_until=decision.risk_expires_at,
                                    fact=AcceptedExceptionFact(justification=decision.justification,
                                                               owner=decision.decided_by))
                findings = [f.model_copy(update={"status": FindingStatus.RISK_ACCEPTED,
                                                 "accepted_exception_memory_id": memory.memory_id}) for f in targets]
        if findings:
            update["findings"] = findings
        update["approved_actions"] = approved

        await deps.cases.decision_recorded(decision)
        await rec.emit(EventType.HUMAN_DECISION_RECORDED, case.case_id, agent=AgentName.HUMAN,
                       handoff_id=req.handoff_id, payload={
                           "request_id": req.request_id, "kind": req.kind.value, "verdict": decision.verdict.value,
                           "decided_by": decision.decided_by, "justification": decision.justification})
        if memory is not None:
            await deps.memory.put(memory)
            await rec.emit(EventType.MEMORY_WRITTEN, case.case_id, agent=AgentName.HUMAN, payload={
                "memory_id": memory.memory_id, "kind": memory.kind.value, "system": memory.system.value,
                "account_id": memory.account_id, "valid_until": memory.valid_until and memory.valid_until.isoformat()})

        if pending[1:]:
            return Command(goto="human_review", update=update)
        return Command(goto="execute_actions" if approved else "supervisor", update=update)

    # --------------------------------------------------------- execute actions
    async def execute_actions(state: CaseState) -> Command:
        case = state["case"]
        current = {f.finding_id: f for f in state.get("findings", [])}
        updated: list[Finding] = []
        new_evidence = []
        ops = {RemediationKind.REMOVE_GITHUB_MEMBERSHIP: deps.systems.github_remove_member,
               RemediationKind.DEACTIVATE_AWS_ACCESS_KEY: deps.systems.aws_deactivate_key,
               RemediationKind.DISABLE_IDP_ACCOUNT: deps.systems.idp_disable}
        for action in state.get("approved_actions", []):
            with span("action.execute", **{"assurance.action": action.action_key}) as sp:
                try:
                    after = await ops[action.kind](action.target)  # idempotent in the target system
                    ev = EvidenceRecord.capture(case_id=case.case_id, system=action.system,
                                                query=f"post-remediation state: {action.action_key}",
                                                snapshot=after, summary=f"After {action.kind.value}: {action.target}",
                                                collected_by=AgentName.SYSTEM, run_id=None)
                    await deps.cases.save_evidence(ev)
                    new_evidence.append(ev.ref())
                    updated += [current[fid].model_copy(update={"status": FindingStatus.REMEDIATED,
                                                                "remediation_evidence_id": ev.evidence_id})
                                for fid in action.finding_ids if fid in current]
                    status, error = "executed", None
                except Exception as e:  # leave findings 'remediation_approved'; the report shows it
                    log.exception("remediation failed: %s", action.action_key)
                    status, error = "failed", str(e)[:300]
                set_attrs(sp, **{"assurance.status": status})
            await rec.emit(EventType.ACTION_EXECUTED, case.case_id, agent=AgentName.SYSTEM, payload={
                "action": action.action_key, "status": status, "error": error,
                "evidence_id": new_evidence[-1].evidence_id if status == "executed" else None})
        return Command(goto="supervisor", update={"approved_actions": [], "findings": updated,
                                                  "evidence": new_evidence})

    # ---------------------------------------------------------------- finalize
    async def finalize(state: CaseState) -> dict:
        case = state["case"]
        findings = state.get("findings", [])
        report = CaseReport.build(case_id=case.case_id, employee_id=case.employee_id, as_of=case.as_of,
                                  plan=state["plan"], identities=state.get("identities", []),
                                  results=state.get("test_results", []), findings=findings,
                                  decisions=state.get("decisions", []), evidence=state.get("evidence", []))
        await deps.cases.close_case(report)
        for f in findings:  # the next case about this person starts from what this one found
            await deps.memory.put(MemoryItem(
                memory_id=f"mem_{case.case_id}_{f.finding_id}", subject=case.employee_id, system=f.system,
                account_id=f.account_id, valid_from=case.as_of,
                provenance=Provenance(source="case_close", decided_by="system", case_id=case.case_id,
                                      evidence_ids=f.evidence_ids),
                fact=PriorFindingFact(finding_id=f.finding_id, rule=f.rule, severity=f.severity,
                                      status_at_close=f.status.value, title=f.title)))
        await rec.emit(EventType.CASE_CLOSED, case.case_id, agent=AgentName.SYSTEM, payload={
            "conclusion": report.conclusion.value, "plan_version": report.plan.version,
            "findings": {f.finding_id: f.status.value for f in findings},
            "untested": [r.test_id for r in report.test_results if r.outcome.value == "untested"]})
        return {"report": report}

    g = StateGraph(CaseState)
    g.add_node("intake", intake)
    g.add_node("supervisor", supervisor, destinations=(*(n.value for n in SpecialistName), "finalize"))
    for name in SpecialistName:
        g.add_node(name.value, make_specialist(name), destinations=("supervisor", "human_review"))
    g.add_node("human_review", human_review, destinations=("human_review", "execute_actions", "supervisor"))
    g.add_node("execute_actions", execute_actions, destinations=("supervisor",))
    g.add_node("finalize", finalize)
    g.add_edge(START, "intake")
    g.add_edge("intake", "supervisor")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
