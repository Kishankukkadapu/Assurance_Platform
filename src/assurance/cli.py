"""`assurance-demo`: run a leaver check for Jane Smith (emp_1042) end to end.

    assurance-demo --offline        # scripted model, no API key
    assurance-demo                  # Claude (needs ANTHROPIC_API_KEY)
    ASSURANCE_DATABASE_URL=postgresql://... assurance-demo   # Postgres instead of in-memory

You act as the human reviewer when the case pauses for a decision.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import timedelta

from .config import Settings
from .contracts import CaseReport, HumanDecision, HumanDecisionRequest, TerminationEvent, Verdict
from .observability.tracing import setup_tracing
from .persistence.checkpointer import open_persistence
from .service import AssuranceService, build_service, seed_demo_memory
from .tools.systems import TERMINATED_AT

DIM, BOLD, RESET = "\033[2m", "\033[1m", "\033[0m"


def _progress(chunk: dict) -> None:
    print(f"{DIM}  [{chunk.get('agent')}] {chunk.get('text')}{RESET}")


async def _ask(prompt: str) -> str:
    return (await asyncio.to_thread(input, prompt)).strip()


async def _decide(req: HumanDecisionRequest, auto: bool, now) -> HumanDecision:
    print(f"\n{BOLD}Decision needed ({req.kind.value}){RESET} - requested by {req.requested_by.value}")
    print(f"  {req.question}\n  why: {req.rationale}\n  evidence: {', '.join(req.evidence_ids)}")
    options = [v.value for v in req.options]
    if auto:
        verdict = Verdict(options[0])
        print(f"  --auto: {verdict.value}")
        return HumanDecision(request_id=req.request_id, verdict=verdict, decided_by="demo.reviewer",
                             justification="auto-approved in demo")
    while True:
        choice = await _ask(f"  {'/'.join(options)} > ")
        if choice in options:
            break
    verdict = Verdict(choice)
    who = await _ask("  your name > ") or "demo.reviewer"
    why = await _ask("  justification (optional) > ") or None
    expires = None
    if verdict == Verdict.ACCEPT_RISK:
        why = why or "accepted in demo"
        days = await _ask("  risk accepted for how many days? > ")
        expires = now + timedelta(days=int(days or 30))
    return HumanDecision(request_id=req.request_id, verdict=verdict, decided_by=who, justification=why,
                         risk_expires_at=expires)


def _print_report(r: CaseReport) -> None:
    print(f"\n{BOLD}Case {r.case_id}: {r.conclusion.value.upper()}{RESET}  (as of {r.as_of:%Y-%m-%d %H:%M} UTC, "
          f"plan v{r.plan.version})")
    print("Plan:")
    for s in r.plan.steps:
        added = f" (added v{s.added_in_version})" if s.added_in_version > 1 else ""
        print(f"  {s.step_id} {s.agent.value:<24} {s.status.value:<8}{added} {s.objective[:80]}")
    print("Linked accounts:")
    for i in r.identities:
        print(f"  {i.system.value}:{i.account_id}  via {i.source.value}{f' ({i.memory_id})' if i.memory_id else ''}")
    print("Tests:")
    for t in r.test_results:
        print(f"  {t.outcome.value:<10} {t.test_id}\n  {DIM}{'':<10} {t.rationale[:140]}{RESET}")
    print("Findings:")
    for f in r.findings or []:
        print(f"  [{f.severity.value}] {f.status.value:<20} {f.title}"
              f"{f'  ticket {f.ticket_id}' if f.ticket_id else ''}")
    if not r.findings:
        print("  none")


async def _print_trace(svc: AssuranceService, case_id: str) -> None:
    print(f"\n{BOLD}Decision log{RESET}")
    for e in await svc.events(case_id):
        if e.type.value in ("llm.call", "tool.call", "evidence.collected"):
            continue
        brief = {k: v for k, v in e.payload.items() if k in (
            "to_agent", "objective", "status", "summary", "changes", "rule", "action", "verdict", "decided_by",
            "valid", "ignored", "memory_id", "conclusion", "question", "steps")}
        print(f"  {e.created_at:%H:%M:%S} {e.type.value:<18} {(e.agent.value if e.agent else ''):<24} "
              f"{e.step_id or '':<4} {brief}")


async def main_async(args: argparse.Namespace) -> int:
    settings = Settings()
    setup_tracing(settings)
    async with open_persistence(settings.database_url) as p:
        svc = build_service(settings, p, offline=args.offline)
        if not args.no_memory:
            await seed_demo_memory(p.memory)
        event = TerminationEvent(employee_id="emp_1042", terminated_at=TERMINATED_AT)
        print(f"{BOLD}HR event{RESET} {event.event_id}: emp_1042 terminated {TERMINATED_AT:%Y-%m-%d %H:%M} UTC")
        out = await svc.handle_termination(event, on_progress=_progress)
        while out.status == "awaiting_human":
            decision = await _decide(out.decision_request, args.auto, svc.clock())
            out = await svc.submit_decision(out.case_id, decision, on_progress=_progress)
        _print_report(out.report)
        if args.trace or (not args.auto and (await _ask("\nShow decision log? [y/N] ")).lower() == "y"):
            await _print_trace(svc, out.case_id)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Assurance Platform: leaver access check demo")
    ap.add_argument("--offline", action="store_true", help="use the scripted model instead of Claude")
    ap.add_argument("--auto", action="store_true", help="approve every decision automatically")
    ap.add_argument("--trace", action="store_true", help="print the decision log at the end")
    ap.add_argument("--no-memory", action="store_true", help="start without memory from earlier cases")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
