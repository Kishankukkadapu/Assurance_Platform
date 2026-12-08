"""Supervisor: writes and revises the typed plan. It never dispatches steps itself -
`plan_engine.next_ready_step` does - and it never sees tool chatter, only typed results."""

from __future__ import annotations

from ..contracts import CaseInfo, HandoffResult, Plan, Recall
from .registry import CARDS

_ROSTER = "\n".join(f'<agent name="{c.name.value}">{c.role}</agent>' for c in CARDS.values())

PLAN_SYSTEM = f"""You are the Supervisor of an access-assurance team. A case checks that a departed
employee's access was removed from every system on time, was not used afterwards, and that any
gap is fixed. You write the plan; specialists do the work; code runs the plan in order.

Specialists:
{_ROSTER}

Write a plan:
- Steps are ids s1, s2, ... Each step has one specialist, one self-contained objective, the systems
  it covers, and depends_on (earlier steps only).
- Evidence must be collected before it is tested; testing comes before remediation.
- Prefer few, meaningful steps (3-6). Split collection by system only when it helps, e.g. when one
  system is known to be slow or unreliable.
- Use what memory says: if earlier cases confirmed an identity or recorded findings for this person,
  mention it in the relevant objective so the specialist checks it.
- Only systems listed in the case scope may appear."""

REVISE_SYSTEM = f"""You are the Supervisor of an access-assurance team. A specialist just reported a
result that may need the plan to change. Decide the smallest change that lets the case finish with
sound conclusions, or no change.

Specialists:
{_ROSTER}

Operations:
- add_step: a new step (new id, continuing the numbering). Typical: when the tester asks for evidence,
  add an evidence_collector step for exactly that evidence, then a control_tester step that depends
  on it to re-test. Pending steps that came after the reporting step will automatically wait for
  the steps you add.
- retry_step: run a failed step again (at most once more).
- skip_step: drop a pending step that can no longer help.
Rules:
- A system that stayed unreachable after a retry is a scope limitation, not something to retry forever.
- Don't re-do work that already succeeded.
- Return an empty ops list if the plan should continue unchanged."""


def _case_block(case: CaseInfo) -> str:
    return (f'<case id="{case.case_id}" kind="{case.kind.value}" employee_id="{case.employee_id}" '
            f'terminated_at="{case.terminated_at.isoformat()}" as_of="{case.as_of.isoformat()}" '
            f'sla_hours="{case.sla_hours}" systems_in_scope="{",".join(s.value for s in case.systems)}"/>')


def render_plan_prompt(case: CaseInfo, recall: Recall) -> str:
    mem = [f"- {m.kind.value}: system={m.system and m.system.value} account={m.account_id} "
           f"(decided by {m.provenance.decided_by} in {m.provenance.case_id})" for m in recall.valid]
    ignored = [f"- {d}" for d in recall.describe_ignored()]
    return "\n".join([
        _case_block(case),
        "<memory valid_as_of_case>", *(mem or ["none"]), "</memory>",
        "<memory_ignored>", *(ignored or ["none"]), "</memory_ignored>",
        "Write the plan for this case.",
    ])


def _render_plan(plan: Plan) -> list[str]:
    return [f'<plan version="{plan.version}">',
            *(f'  <step id="{s.step_id}" agent="{s.agent.value}" status="{s.status.value}" attempts="{s.attempts}" '
              f'depends_on="{",".join(s.depends_on)}" systems="{",".join(x.value for x in s.systems)}">'
              f"{s.objective}</step>" for s in plan.steps),
            "</plan>"]


def render_revise_prompt(case: CaseInfo, plan: Plan, result: HandoffResult) -> str:
    reqs = [f'  <evidence_request system="{r.system.value}" need="{r.need}">{r.reason}</evidence_request>'
            for r in result.evidence_requests]
    return "\n".join([
        _case_block(case), *_render_plan(plan),
        f'<latest_result step="{result.step_id}" agent="{result.agent.value}" status="{result.status.value}" '
        f'blocked_systems="{",".join(s.value for s in result.blocked_systems)}">',
        f"  <summary>{result.summary}</summary>", *reqs,
        f"  <error>{result.error}</error>" if result.error else "",
        "</latest_result>",
        "Decide the plan change, if any.",
    ])
