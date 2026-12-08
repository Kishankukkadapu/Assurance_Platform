"""Tools for the access-removal (leaver) check, grouped by the specialist that may use them."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import Field

from ..contracts import (
    REMEDIATION_SYSTEM,
    ControlRule,
    ControlTestResult,
    DecisionKind,
    EventType,
    Finding,
    FindingStatus,
    HumanDecisionRequest,
    IdentityLink,
    LinkSource,
    MemoryKind,
    Outcome,
    RemediationAction,
    RemediationKind,
    SpecialistName,
    System,
    make_test_id,
)
from .base import ToolContext, ToolError, ToolInput, ToolRegistry, ToolSpec
from .evaluate import account_state, deprovisioning_facts, find_account, mentions
from .systems import SystemUnavailable


def _unavailable(system: System, e: Exception) -> ToolError:
    return ToolError(f"{system.value} unavailable: {e}. Retry once. If it fails again, finish with "
                     f"'{system.value}' in blocked_systems - do not guess.")


async def _recall(ctx: ToolContext, kind: MemoryKind, system: System | None = None, account_id: str | None = None):
    recall = await ctx.memory.recall(ctx.case.employee_id, as_of=ctx.case.as_of, kind=kind, system=system,
                                     account_id=account_id)
    await ctx.recorder.emit(EventType.MEMORY_RECALLED, ctx.case.case_id, agent=ctx.agent,
                            step_id=ctx.request.step_id, handoff_id=ctx.request.handoff_id, run_id=ctx.run_id,
                            payload={"kind": kind.value, "system": system and system.value, "account_id": account_id,
                                     "valid": [m.memory_id for m in recall.valid],
                                     "ignored": recall.describe_ignored()})
    return recall


# ================================================================ Evidence Collector
class EmployeeIn(ToolInput):
    employee_id: str


class QueryIn(ToolInput):
    query: str = Field(description="Email, name or login fragment")


class NoArgs(ToolInput):
    pass


class KeyActivityIn(ToolInput):
    access_key_id: str
    start: datetime = Field(description="ISO 8601 UTC")
    end: datetime = Field(description="ISO 8601 UTC")


async def get_hr_record(i: EmployeeIn, ctx: ToolContext):
    emp = await ctx.systems.hr_get_employee(i.employee_id)
    if emp is None:
        raise ToolError(f"No HR record for {i.employee_id}")
    rec = await ctx.capture(System.HR, f"GET /employees/{i.employee_id}", {"employee": emp},
                            f"HR record {i.employee_id} ({emp['name']}): {emp['status']}, "
                            f"terminated_at={emp['terminated_at']}")
    return {"evidence_id": rec.evidence_id, "employee": emp}


async def search_idp_accounts(i: QueryIn, ctx: ToolContext):
    try:
        accounts = await ctx.systems.idp_search(i.query)
    except SystemUnavailable as e:
        raise _unavailable(System.IDP, e) from e
    rec = await ctx.capture(System.IDP, f"GET /users?search={i.query}", {"query": i.query, "accounts": accounts},
                            f"{len(accounts)} IdP account(s) matching '{i.query}'")
    return {"evidence_id": rec.evidence_id, "accounts": accounts}


async def list_github_members(_: NoArgs, ctx: ToolContext):
    try:
        members = await ctx.systems.github_members()
    except SystemUnavailable as e:
        raise _unavailable(System.GITHUB, e) from e
    rec = await ctx.capture(System.GITHUB, "GET /orgs/northwind/members", {"org": "northwind", "members": members},
                            f"GitHub org members: {len(members)}")
    return {"evidence_id": rec.evidence_id, "members": members}


async def list_aws_iam_users(_: NoArgs, ctx: ToolContext):
    try:
        users = await ctx.systems.aws_users()
    except SystemUnavailable as e:
        raise _unavailable(System.AWS, e) from e
    rec = await ctx.capture(System.AWS, "iam:ListUsers + ListAccessKeys + GetAccessKeyLastUsed", {"users": users},
                            f"AWS IAM users with access keys: {len(users)}")
    return {"evidence_id": rec.evidence_id, "users": users}


async def get_aws_key_activity(i: KeyActivityIn, ctx: ToolContext):
    if i.end <= i.start:
        raise ToolError("end must be after start")
    try:
        events = await ctx.systems.aws_key_activity(i.access_key_id, i.start, i.end)
    except SystemUnavailable as e:
        raise _unavailable(System.AWS, e) from e
    rec = await ctx.capture(
        System.AWS, f"cloudtrail:LookupEvents AccessKeyId={i.access_key_id} {i.start.isoformat()}..{i.end.isoformat()}",
        {"access_key_id": i.access_key_id, "window": {"start": i.start.isoformat(), "end": i.end.isoformat()},
         "events": events},
        f"{len(events)} CloudTrail event(s) for {i.access_key_id}")
    return {"evidence_id": rec.evidence_id, "events": events}


async def search_tickets(i: QueryIn, ctx: ToolContext):
    try:
        tickets = await ctx.systems.tickets_search(i.query)
    except SystemUnavailable as e:
        raise _unavailable(System.TICKETING, e) from e
    rec = await ctx.capture(System.TICKETING, f"GET /tickets?q={i.query}", {"query": i.query, "tickets": tickets},
                            f"{len(tickets)} ticket(s) matching '{i.query}'")
    return {"evidence_id": rec.evidence_id, "tickets": tickets}


async def recall_identity_links(_: NoArgs, ctx: ToolContext):
    recall = await _recall(ctx, MemoryKind.IDENTITY_LINK)
    return {"valid": [{"memory_id": m.memory_id, "system": m.system, "account_id": m.account_id,
                       "decided_by": m.provenance.decided_by, "decided_at": m.provenance.decided_at,
                       "from_case": m.provenance.case_id} for m in recall.valid],
            "ignored": recall.describe_ignored()}


class LinkIn(ToolInput):
    system: Literal[System.IDP, System.GITHUB, System.AWS]
    account_id: str
    evidence_id: str = Field(description="Evidence in which this account appears")
    confidence: Literal["exact", "probable"] = Field(
        description="exact: the HR email is on the account. probable: likely but unproven -> a human is asked")
    matched_on: list[Literal["email", "username", "name", "tag", "memory"]]
    memory_id: str | None = Field(description="A recalled identity_link memory that confirms this match, or null")
    reason: str = Field(description="Why you believe this account belongs to the employee")


async def _hr_record(ctx: ToolContext):
    for rec in await ctx.all_evidence(System.HR):
        emp = rec.snapshot.get("employee", {})
        if emp.get("employee_id") == ctx.case.employee_id:
            return rec, emp
    raise ToolError("Collect the employee's HR record first.")


async def link_identity(i: LinkIn, ctx: ToolContext):
    rec = await ctx.evidence(i.evidence_id)
    if rec.system != i.system or find_account(rec, i.account_id) is None:
        raise ToolError(f"Account {i.account_id} is not in evidence {i.evidence_id} ({rec.system.value}).")
    hr_rec, emp = await _hr_record(ctx)
    base = dict(employee_id=ctx.case.employee_id, system=i.system, account_id=i.account_id, evidence_id=rec.evidence_id)

    if i.memory_id:
        m = await ctx.memory.get(i.memory_id)
        if (m is None or m.kind != MemoryKind.IDENTITY_LINK or m.subject != ctx.case.employee_id
                or m.system != i.system or m.account_id != i.account_id):
            raise ToolError(f"Memory {i.memory_id} does not confirm {i.system.value}:{i.account_id}.")
        if not m.is_valid(ctx.case.as_of):
            raise ToolError(f"Memory {i.memory_id} is not valid as of {ctx.case.as_of:%Y-%m-%d}; it cannot be relied on.")
        link = IdentityLink(**base, matched_on=["memory"], source=LinkSource.MEMORY, memory_id=m.memory_id)
    elif i.confidence == "exact":
        if not mentions(rec, emp["email"]):
            raise ToolError(f"The HR email {emp['email']} is not on {i.account_id}, so this is not an exact match. "
                            "Check memory, or link with confidence=probable so a human can confirm.")
        link = IdentityLink(**base, matched_on=i.matched_on, source=LinkSource.RULE)
    else:
        async with ctx.artifacts.lock:
            if any(r.identity and r.identity.key == (i.system.value, i.account_id) for r in ctx.artifacts.human_requests):
                return "Already queued for human confirmation."
            ctx.artifacts.human_requests.append(HumanDecisionRequest(
                kind=DecisionKind.IDENTITY_CONFIRMATION, case_id=ctx.case.case_id,
                question=f"Does {i.system.value} account '{i.account_id}' belong to {emp['name']} ({emp['employee_id']})?",
                rationale=i.reason, requested_by=SpecialistName.EVIDENCE_COLLECTOR,
                handoff_id=ctx.request.handoff_id, evidence_ids=[rec.evidence_id, hr_rec.evidence_id],
                identity=IdentityLink(**base, matched_on=i.matched_on, source=LinkSource.HUMAN)))
        return "Queued for human confirmation. Do not treat this account as linked."
    ctx.artifacts.identities[link.key] = link
    return f"Linked {i.system.value}:{i.account_id} to {ctx.case.employee_id} (source={link.source.value})."


# ================================================================ Control Tester
class EvidenceIdIn(ToolInput):
    evidence_id: str


class AccountIn(ToolInput):
    system: Literal[System.IDP, System.GITHUB, System.AWS]
    account_id: str


async def read_evidence(i: EvidenceIdIn, ctx: ToolContext):
    rec = await ctx.evidence(i.evidence_id)
    return {"evidence_id": rec.evidence_id, "system": rec.system, "query": rec.query,
            "collected_at": rec.collected_at, "content_hash": rec.content_hash, "snapshot": rec.snapshot}


async def evaluate_deprovisioning(i: AccountIn, ctx: ToolContext):
    if ctx.identity(i.system, i.account_id) is None:
        raise ToolError(f"{i.system.value}:{i.account_id} is not linked to the employee. Only linked accounts "
                        "can be tested; request evidence if a link is missing.")
    recs = await ctx.all_evidence(i.system)
    listing = [r for r in recs if find_account(r, i.account_id) is not None]
    if not listing:
        raise ToolError(f"No evidence lists {i.system.value}:{i.account_id}.")
    latest = listing[-1]
    state = account_state(latest, i.account_id)
    activity_recs = [r for r in recs if isinstance(r.snapshot, dict)
                     and r.snapshot.get("access_key_id") in state.access_key_ids]
    events = [e for r in activity_recs for e in r.snapshot["events"]] if activity_recs else None
    facts = deprovisioning_facts(state=state, terminated_at=ctx.case.terminated_at, as_of=ctx.case.as_of,
                                 sla_hours=ctx.case.sla_hours, activity_events=events)
    facts["evidence_ids"] = [latest.evidence_id, *(r.evidence_id for r in activity_recs)]
    return facts


async def recall_accepted_exceptions(i: AccountIn, ctx: ToolContext):
    recall = await _recall(ctx, MemoryKind.ACCEPTED_EXCEPTION, i.system, i.account_id)
    return {"valid": [{"memory_id": m.memory_id, "rule": m.fact.rule, "justification": m.fact.justification,
                       "owner": m.fact.owner, "valid_until": m.valid_until} for m in recall.valid],
            "ignored": recall.describe_ignored(),
            "note": "Only 'valid' exceptions may be relied on. Ignored ones must not change an outcome."}


class RecordResultIn(ToolInput):
    rule: ControlRule
    system: System
    account_id: str = Field(description="Account id, or the ticket id for offboarding_ticket_accurate")
    outcome: Outcome
    rationale: str = Field(description="The facts behind the outcome, with dates")
    evidence_ids: list[str]
    exception_memory_id: str | None = Field(description="A VALID accepted-exception memory you relied on, or null")


async def record_test_result(i: RecordResultIn, ctx: ToolContext):
    if i.rule != ControlRule.OFFBOARDING_TICKET_ACCURATE and ctx.identity(i.system, i.account_id) is None:
        raise ToolError(f"{i.system.value}:{i.account_id} is not linked to the employee.")
    for eid in i.evidence_ids:
        await ctx.evidence(eid)  # raises on unknown / tampered evidence
    if i.exception_memory_id:
        m = await ctx.memory.get(i.exception_memory_id)
        ok = (m is not None and m.kind == MemoryKind.ACCEPTED_EXCEPTION and m.system == i.system
              and m.account_id == i.account_id and m.fact.rule in (None, i.rule))
        if not ok:
            raise ToolError(f"Memory {i.exception_memory_id} is not an accepted exception for this account/rule.")
        if not m.is_valid(ctx.case.as_of):
            raise ToolError(f"Accepted exception {m.memory_id} is not valid as of {ctx.case.as_of:%Y-%m-%d} "
                            f"(valid_until={m.valid_until}). It cannot be relied on.")
        if i.outcome != Outcome.EXCEPTION:
            raise ToolError("An accepted exception documents an exception; record outcome=exception.")
    test_id = make_test_id(i.rule, i.system, i.account_id)
    result = ControlTestResult(test_id=test_id, rule=i.rule, system=i.system, account_id=i.account_id,
                               outcome=i.outcome, rationale=i.rationale, evidence_ids=i.evidence_ids,
                               exception_memory_id=i.exception_memory_id, run_id=ctx.run_id)
    ctx.artifacts.results[test_id] = result
    if result.outcome == Outcome.EXCEPTION:
        f = Finding.from_result(result)
        ctx.artifacts.findings[f.finding_id] = f
        return f"Recorded {test_id} = exception; finding {f.finding_id} ({f.severity.value}, {f.status.value})."
    ctx.artifacts.findings.pop(f"fnd:{test_id}", None)
    return f"Recorded {test_id} = {result.outcome.value}."


# ================================================================ Remediation Coordinator
class ProposeIn(ToolInput):
    kind: RemediationKind
    account_id: str
    target: str = Field(description="Exactly what to change: GitHub login, AWS access key id, or IdP login")
    finding_ids: list[str]
    rationale: str


async def propose_remediation(i: ProposeIn, ctx: ToolContext):
    findings = {f.finding_id: f for f in ctx.request.findings}
    system = REMEDIATION_SYSTEM[i.kind]
    cited: list[Finding] = []
    for fid in i.finding_ids:
        f = findings.get(fid)
        if f is None or f.status != FindingStatus.OPEN:
            raise ToolError(f"{fid} is not an open finding in this case.")
        if f.system != system or f.account_id != i.account_id:
            raise ToolError(f"{fid} is about {f.system.value}:{f.account_id}, not {system.value}:{i.account_id}.")
        cited.append(f)
    evidence_ids = sorted({e for f in cited for e in f.evidence_ids})
    if not any(mentions(rec, i.target) for rec in [await ctx.evidence(e) for e in evidence_ids]):
        raise ToolError(f"Target '{i.target}' does not appear in the findings' evidence. Propose only changes "
                        "to things the evidence shows.")
    action = RemediationAction(kind=i.kind, system=system, account_id=i.account_id, target=i.target,
                               finding_ids=i.finding_ids)
    async with ctx.artifacts.lock:
        if any(r.action and r.action.action_key == action.action_key for r in ctx.artifacts.human_requests):
            raise ToolError("This action is already proposed.")
        ctx.artifacts.human_requests.append(HumanDecisionRequest(
            kind=DecisionKind.REMEDIATION_APPROVAL, case_id=ctx.case.case_id,
            question=f"Approve {i.kind.value.replace('_', ' ')} '{i.target}' ({system.value} account {i.account_id})?",
            rationale=i.rationale, requested_by=SpecialistName.REMEDIATION_COORDINATOR,
            handoff_id=ctx.request.handoff_id, action=action, evidence_ids=evidence_ids))
    return "Proposed. A human will approve, reject or accept the risk. It has NOT been executed."


class TicketIn(ToolInput):
    finding_ids: list[str]
    title: str
    body: str
    priority: Literal["low", "normal", "high"]


async def open_ticket(i: TicketIn, ctx: ToolContext):
    findings = {f.finding_id: f for f in ctx.request.findings}
    missing = [fid for fid in i.finding_ids if fid not in findings]
    if missing:
        raise ToolError(f"Unknown findings {missing}")
    ticket = await ctx.systems.tickets_create(i.title, i.body, i.priority)
    for fid in i.finding_ids:
        ctx.artifacts.findings[fid] = findings[fid].model_copy(update={"ticket_id": ticket["ticket_id"]})
    return ticket


# ================================================================ Registry
TOOLS = [
    ToolSpec("get_hr_record", "HR record for an employee (status, termination time, email, manager).",
             EmployeeIn, get_hr_record, "Reading the HR record"),
    ToolSpec("search_idp_accounts", "Search identity-provider accounts by email, name or login.",
             QueryIn, search_idp_accounts, "Searching identity provider accounts"),
    ToolSpec("list_github_members", "Full list of GitHub org members (login, name, email, last activity).",
             NoArgs, list_github_members, "Listing GitHub org members"),
    ToolSpec("list_aws_iam_users", "All AWS IAM users with access keys, key status and last-used time.",
             NoArgs, list_aws_iam_users, "Listing AWS IAM users"),
    ToolSpec("get_aws_key_activity", "CloudTrail events made with one access key in a time window.",
             KeyActivityIn, get_aws_key_activity, "Pulling AWS key activity"),
    ToolSpec("search_tickets", "Search IT tickets (e.g. offboarding requests) by text or id.",
             QueryIn, search_tickets, "Searching tickets"),
    ToolSpec("recall_identity_links", "Identity links humans confirmed in earlier cases (valid as of this case).",
             NoArgs, recall_identity_links, "Checking memory for confirmed identities"),
    ToolSpec("link_identity", "Record that an account belongs to the employee, citing evidence or memory. "
             "confidence=probable queues a human confirmation instead of linking.",
             LinkIn, link_identity),
    ToolSpec("read_evidence", "Read a collected evidence snapshot by id.", EvidenceIdIn, read_evidence),
    ToolSpec("evaluate_deprovisioning", "Computed facts for one linked account: removed or not, hours to "
             "removal vs SLA, activity after termination. Date math done for you.",
             AccountIn, evaluate_deprovisioning, "Evaluating account removal"),
    ToolSpec("recall_accepted_exceptions", "Risk acceptances humans recorded for this account, as of this case.",
             AccountIn, recall_accepted_exceptions, "Checking memory for accepted exceptions"),
    ToolSpec("record_test_result", "Record the outcome of one control test, citing evidence. "
             "outcome=exception creates a finding.", RecordResultIn, record_test_result),
    ToolSpec("propose_remediation", "Propose a change to fix a finding. A human must approve; nothing is "
             "executed by this tool.", ProposeIn, propose_remediation, "Proposing remediation"),
    ToolSpec("open_ticket", "Open a tracking ticket for findings.", TicketIn, open_ticket, "Opening a ticket"),
]


def build_registry() -> ToolRegistry:
    return ToolRegistry(TOOLS)
