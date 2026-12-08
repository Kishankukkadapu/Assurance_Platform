"""A scripted stand-in for Claude: deterministic, offline, no API key.

It implements the same `LLMGateway` protocol as `ClaudeGateway` and behaves like a competent
model would on the leaver-check scenario: it calls the same tools, reads their results and
ends every specialist run with `submit_result`. Everything around it - contracts, tools,
evidence hashing, plan validation, memory, human review, persistence - is the real code.

Used by the tests and by `assurance-demo --offline`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from typing import Any

from pydantic import BaseModel

from .contracts import (
    AgentName,
    EventType,
    LLMCallPayload,
    PlanDraft,
    PlanRevisionDraft,
    RevisionOp,
    RevisionOpKind,
    SpecialistName,
    StepDraft,
    System,
)

Call = tuple[str, dict[str, Any]]  # (tool name, input)
ToolOut = tuple[str, dict[str, Any], bool, Any]  # (name, input, ok, parsed content)
Script = Generator[list[Call], list[ToolOut], None]


# ------------------------------------------------------------------ fake API objects
class _Block(BaseModel):
    type: str
    id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None
    text: str | None = None


class _Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0


class _Message(BaseModel):
    content: list[_Block]
    stop_reason: str = "tool_use"
    usage: _Usage = _Usage()
    model: str = "scripted"


def submit(status: str, summary: str, *, evidence_requests: list[dict] | None = None,
           blocked_systems: list[str] | None = None, error: str | None = None) -> list[Call]:
    return [("submit_result", {"status": status, "summary": summary, "evidence_requests": evidence_requests or [],
                               "blocked_systems": blocked_systems or [], "error": error})]


def _attr(text: str, name: str) -> str:
    m = re.search(rf'{name}="([^"]*)"', text)
    return m.group(1) if m else ""


def _ok(outs: list[ToolOut], name: str) -> list[Any]:
    return [c for n, _, ok, c in outs if n == name and ok]


# ------------------------------------------------------------------ specialists
def evidence_collector(req: str) -> Script:
    emp_id, term, as_of = _attr(req, "employee_id"), _attr(req, "terminated_at"), _attr(req, "as_of")
    objective = re.search(r"<objective>(.*?)</objective>", req, re.S).group(1)

    keys = sorted(set(re.findall(r"AKIA[A-Z0-9]+", objective)))
    if keys:  # targeted follow-up: key activity requested by the tester
        for attempt in (1, 2):
            outs = yield [("get_aws_key_activity", {"access_key_id": k, "start": term, "end": as_of}) for k in keys]
            if all(ok for _, _, ok, _ in outs):
                n = sum(len(c["events"]) for c in _ok(outs, "get_aws_key_activity"))
                yield submit("completed", f"Collected CloudTrail activity for {', '.join(keys)}: {n} event(s)"
                                          f"{' (succeeded on retry)' if attempt == 2 else ''}.")
                return
        yield submit("completed", "AWS key activity stayed unavailable after a retry.", blocked_systems=["aws"])
        return

    outs = yield [("get_hr_record", {"employee_id": emp_id}), ("recall_identity_links", {}),
                  ("list_github_members", {}), ("list_aws_iam_users", {})]
    hr = _ok(outs, "get_hr_record")[0]
    emp, hr_ev = hr["employee"], hr["evidence_id"]
    remembered = {(m["system"], m["account_id"]): m["memory_id"] for m in _ok(outs, "recall_identity_links")[0]["valid"]}
    gh = _ok(outs, "list_github_members")[0]
    aws = _ok(outs, "list_aws_iam_users")[0]

    outs = yield [("search_idp_accounts", {"query": emp["email"]}), ("search_tickets", {"query": emp_id})]
    idp = _ok(outs, "search_idp_accounts")[0]

    surname = emp["name"].split()[-1].lower()
    links: list[Call] = []

    def link(system: str, account: str, ev: str, confidence: str, matched: list[str], reason: str) -> None:
        mem = remembered.get((system, account))
        links.append(("link_identity", {
            "system": system, "account_id": account, "evidence_id": ev, "memory_id": mem,
            "confidence": "exact" if mem else confidence, "matched_on": ["memory"] if mem else matched,
            "reason": f"confirmed in an earlier case ({mem})" if mem else reason}))

    for a in idp["accounts"]:
        if a["login"].lower() == emp["email"].lower():
            link("idp", a["login"], idp["evidence_id"], "exact", ["email"], "IdP login is the HR email")
    for m in gh["members"]:
        if (m.get("email") or "").lower() == emp["email"].lower():
            link("github", m["login"], gh["evidence_id"], "exact", ["email"], "GitHub email is the HR email")
        elif surname in (m.get("name") or "").lower() or surname in m["login"].lower():
            link("github", m["login"], gh["evidence_id"], "probable", ["name", "username"],
                 f"Name '{m['name']}' / login '{m['login']}' resemble {emp['name']}; no email on the account")
    for u in aws["users"]:
        if (u.get("tags", {}).get("email") or "").lower() == emp["email"].lower():
            link("aws", u["user_name"], aws["evidence_id"], "exact", ["email", "tag"], "IAM user email tag is the HR email")

    outs = yield links
    linked = [c for n, _, ok, c in outs if n == "link_identity" and ok and str(c).startswith("Linked")]
    queued = [c for n, _, ok, c in outs if n == "link_identity" and ok and "human confirmation" in str(c)]
    yield submit("completed", f"HR record {hr_ev}; {len(linked)} account(s) linked"
                              f"{f', {len(queued)} awaiting human confirmation' if queued else ''}; "
                              "offboarding tickets collected.")


def control_tester(req: str) -> Script:
    accounts = re.findall(r'<account system="([^"]+)" id="([^"]+)"', req)
    ticket_ev = re.findall(r'<item id="([^"]+)" system="ticketing"', req)
    retest = "re-test" in req.lower()

    calls: list[Call] = []
    for system, acct in accounts:
        a = {"system": system, "account_id": acct}
        calls += [("evaluate_deprovisioning", a), ("recall_accepted_exceptions", a)]
    calls += [("read_evidence", {"evidence_id": e}) for e in ticket_ev]
    outs = yield calls

    facts = {(i["system"], i["account_id"]): c for n, i, ok, c in outs if n == "evaluate_deprovisioning" and ok}
    exceptions = {(i["system"], i["account_id"]): c["valid"]
                  for n, i, ok, c in outs if n == "recall_accepted_exceptions" and ok}
    records: list[Call] = []
    requests: list[dict] = []

    def record(rule: str, system: str, acct: str, outcome: str, why: str, ev: list[str]) -> None:
        valid = [m for m in exceptions.get((system, acct), []) if m["rule"] in (None, rule)]
        records.append(("record_test_result", {
            "rule": rule, "system": system, "account_id": acct, "outcome": outcome, "rationale": why,
            "evidence_ids": ev, "exception_memory_id": valid[0]["memory_id"] if valid and outcome == "exception" else None}))

    for (system, acct), f in facts.items():
        ev = f["evidence_ids"]
        if f["access_removed"]:
            if f.get("within_sla") is False:
                record("access_removed_within_sla", system, acct, "exception",
                       f"Removed {f['hours_to_removal']}h after termination (SLA {f['sla_hours']}h).", ev)
            else:
                record("access_removed_within_sla", system, acct, "pass",
                       f"Removed {f.get('hours_to_removal', '?')}h after termination, within {f['sla_hours']}h.", ev)
        else:
            record("access_removed_within_sla", system, acct, "exception",
                   f"Still active {f['hours_since_termination_still_active']}h after termination "
                   f"(SLA {f['sla_hours']}h).", ev)

        if "detail_needed" in f and not retest:
            requests.append({"system": system, "need": f["detail_needed"],
                             "reason": f"Decide whether {acct} was used after termination and what was done"})
        elif "detail_needed" in f:
            records.append(("record_test_result", {
                "rule": "no_activity_after_termination", "system": system, "account_id": acct, "outcome": "untested",
                "rationale": "Activity detail was requested but could not be collected.", "evidence_ids": ev,
                "exception_memory_id": None}))
        elif f["activity_after_termination"]:
            detail = f.get("activity_events_after_termination") or []
            what = "; ".join(f"{e['time']} {e['event_name']} {e['resource']} from {e['source_ip']}" for e in detail)
            record("no_activity_after_termination", system, acct, "exception",
                   f"Used {f['hours_after_termination_of_last_activity']}h after termination"
                   f"{f': {what}' if what else ''}.", ev)
        else:
            record("no_activity_after_termination", system, acct, "pass", "No activity after termination.", ev)

    still_active = [k for k, f in facts.items() if not f["access_removed"]]
    for t_out in _ok(outs, "read_evidence"):
        for t in t_out["snapshot"]["tickets"]:
            if t["status"] == "Closed" and still_active:
                record("offboarding_ticket_accurate", "ticketing", t["ticket_id"], "exception",
                       f"{t['ticket_id']} closed {t['closed_at']} stating '{t['resolution']}', but "
                       f"{', '.join(f'{s}:{a}' for s, a in still_active)} remained active.",
                       [t_out["evidence_id"], *(facts[k]["evidence_ids"][0] for k in still_active)])
            elif t["status"] == "Closed":
                record("offboarding_ticket_accurate", "ticketing", t["ticket_id"], "pass",
                       "Ticket closed and every linked account is removed.", [t_out["evidence_id"]])

    outs = yield records
    n_exc = sum(1 for _, i, ok, _ in outs if ok and i["outcome"] == "exception")
    if requests:
        yield submit("needs_evidence", f"Recorded {len(records)} result(s), {n_exc} exception(s); "
                                       "need key activity to finish the activity test.", evidence_requests=requests)
    else:
        yield submit("completed", f"Recorded {len(records)} result(s), {n_exc} exception(s).")


def remediation_coordinator(req: str) -> Script:
    findings = re.findall(r'<finding id="([^"]+)" severity="[^"]*" status="open" evidence="([^"]*)">', req)
    by_account: dict[tuple[str, str], list[tuple[str, list[str]]]] = {}
    for fid, ev in findings:
        _, _, system, acct = fid.split(":", 3)
        by_account.setdefault((system, acct), []).append((fid, ev.split(",")))
    if not findings:
        yield submit("completed", "No open findings; nothing to remediate.")
        return

    aws_ev = sorted({e for (s, _), fs in by_account.items() if s == "aws" for _, evs in fs for e in evs})
    outs = yield [("read_evidence", {"evidence_id": e}) for e in aws_ev]
    keys: dict[str, list[str]] = {}
    for c in _ok(outs, "read_evidence"):
        for u in c["snapshot"].get("users", []):
            keys[u["user_name"]] = [k["key_id"] for k in u["access_keys"] if k["status"] == "Active"]

    calls: list[Call] = []
    for (system, acct), fs in by_account.items():
        ids = [fid for fid, _ in fs]
        if system == "github":
            calls.append(("propose_remediation", {"kind": "remove_github_membership", "account_id": acct,
                                                  "target": acct, "finding_ids": ids,
                                                  "rationale": "Departed employee is still an org member."}))
        elif system == "aws":
            for k in keys.get(acct, []):
                calls.append(("propose_remediation", {"kind": "deactivate_aws_access_key", "account_id": acct,
                                                      "target": k, "finding_ids": ids,
                                                      "rationale": "Key is active and was used after termination."}))
        elif system == "idp":
            calls.append(("propose_remediation", {"kind": "disable_idp_account", "account_id": acct, "target": acct,
                                                  "finding_ids": ids, "rationale": "IdP account still active."}))
    calls.append(("open_ticket", {"finding_ids": [fid for fid, _ in findings], "priority": "high",
                                  "title": f"Leaver access exceptions ({len(findings)})",
                                  "body": "\n".join(fid for fid, _ in findings)}))
    outs = yield calls
    proposed = sum(1 for n, _, ok, _ in outs if n == "propose_remediation" and ok)
    ticket = next((c["ticket_id"] for c in _ok(outs, "open_ticket")), None)
    yield submit("completed", f"Proposed {proposed} remediation(s) for approval; tracking ticket {ticket}.")


SCRIPTS = {AgentName.EVIDENCE_COLLECTOR: evidence_collector, AgentName.CONTROL_TESTER: control_tester,
           AgentName.REMEDIATION_COORDINATOR: remediation_coordinator}


# ------------------------------------------------------------------ supervisor
def scripted_plan(prompt: str) -> PlanDraft:
    systems = [System(s) for s in _attr(prompt, "systems_in_scope").split(",")]
    accounts = [s for s in systems if s not in (System.HR, System.TICKETING)]
    mem = re.findall(r"- identity_link: system=(\w+) account=(\S+)", prompt)
    hint = f" Memory has confirmed links ({', '.join(f'{s}:{a}' for s, a in mem)}); reuse them." if mem else ""
    return PlanDraft(
        goal=f"Prove {_attr(prompt, 'employee_id')}'s access was removed everywhere within "
             f"{_attr(prompt, 'sla_hours')}h and not used afterwards; fix any gap",
        rationale="Collect, then test, then remediate. One collection step: all systems are listed by one agent "
                  "so identities are linked consistently." + hint,
        steps=[
            StepDraft(step_id="s1", agent=SpecialistName.EVIDENCE_COLLECTOR, systems=systems, depends_on=[],
                      objective="Collect the HR record, accounts in IdP, GitHub and AWS, and offboarding tickets; "
                                "link each account to the employee." + hint),
            StepDraft(step_id="s2", agent=SpecialistName.CONTROL_TESTER, depends_on=["s1"],
                      systems=[*accounts, System.TICKETING],
                      objective="Test timely removal and post-termination activity per linked account, and whether "
                                "the offboarding ticket was accurate."),
            StepDraft(step_id="s3", agent=SpecialistName.REMEDIATION_COORDINATOR, depends_on=["s2"], systems=accounts,
                      objective="Propose remediation for every open finding and open a tracking ticket."),
        ])


def scripted_revision(prompt: str) -> PlanRevisionDraft:
    step = re.search(r'<latest_result step="([^"]+)"', prompt).group(1)
    n = len(re.findall(r"<step id=", prompt))
    reqs = re.findall(r'<evidence_request system="([^"]+)" need="([^"]+)">', prompt)
    if not reqs:  # failures/blocked systems: the collector already retried; accept the scope limitation
        return PlanRevisionDraft(ops=[], rationale="The collector retried once already; treat it as a scope "
                                                   "limitation rather than retrying again.")
    c, t = f"s{n + 1}", f"s{n + 2}"
    systems = sorted({System(s) for s, _ in reqs})
    need = "; ".join(x for _, x in reqs)
    return PlanRevisionDraft(
        rationale=f"The tester needs more evidence from {step}: collect exactly that, then re-test.",
        ops=[RevisionOp(op=RevisionOpKind.ADD_STEP, step_id=c, reason="tester requested evidence",
                        new_step=StepDraft(step_id=c, agent=SpecialistName.EVIDENCE_COLLECTOR, systems=systems,
                                           depends_on=[step], objective=f"Collect: {need}")),
             RevisionOp(op=RevisionOpKind.ADD_STEP, step_id=t, reason="re-test with the new evidence",
                        new_step=StepDraft(step_id=t, agent=SpecialistName.CONTROL_TESTER, systems=systems,
                                           depends_on=[c], objective="Re-test the linked accounts using the newly "
                                                                     "collected activity evidence."))])


# ------------------------------------------------------------------ gateway
class ScriptedLLM:
    def __init__(self, recorder: Any = None):
        self.recorder = recorder
        self._runs: dict[str, tuple[Script, list[Call]]] = {}
        self.calls: list[str] = []

    async def _record(self, case_id: str, agent: AgentName, purpose: str, **kw: Any) -> None:
        if self.recorder is not None:
            await self.recorder.emit(EventType.LLM_CALL, case_id, agent=agent, payload=LLMCallPayload(
                purpose=purpose, model="scripted", requested_model="scripted", request_id=None, stop_reason="end_turn",
                input_tokens=0, output_tokens=0, latency_ms=0, iteration=kw.pop("iteration", 0)), **kw)

    async def structured(self, *, purpose, system, prompt, output_type, case_id):
        self.calls.append(f"supervisor.{purpose}")
        await self._record(case_id, AgentName.SUPERVISOR, purpose)
        return scripted_plan(prompt) if output_type is PlanDraft else scripted_revision(prompt)

    async def step(self, *, system, tools, messages, case_id, agent, step_id, handoff_id, run_id, iteration):
        self.calls.append(f"{agent.value}.{step_id}.{iteration}")
        if run_id not in self._runs:
            script = SCRIPTS[agent](messages[0]["content"])
            calls = next(script)
        else:
            script, prev = self._runs[run_id]
            results = {r["tool_use_id"]: r for r in messages[-1]["content"]}
            outs: list[ToolOut] = []
            for i, (name, inp) in enumerate(prev):
                r = results.get(f"tu_{run_id}_{iteration - 1}_{i}")
                if r is None:
                    continue
                ok = not r.get("is_error")
                try:
                    content = json.loads(r["content"])
                except (TypeError, ValueError):
                    content = r["content"]
                outs.append((name, inp, ok, content))
            calls = script.send(outs)
        self._runs[run_id] = (script, calls)
        await self._record(case_id, agent, "step", step_id=step_id, handoff_id=handoff_id, run_id=run_id,
                           iteration=iteration)
        return _Message(content=[_Block(type="tool_use", id=f"tu_{run_id}_{iteration}_{i}", name=n, input=inp)
                                 for i, (n, inp) in enumerate(calls)])
