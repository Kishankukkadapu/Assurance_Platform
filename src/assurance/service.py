"""Application service: events in, cases out.

- `handle_termination(event)`: an HR termination event opens a leaver-check case. The case id
  is derived from the event id, so a redelivered event resumes or reports the same case
  instead of opening a second one (at-least-once delivery is normal for event buses).
- The case runs until it finishes or needs a human. It then sits in the checkpointer -
  minutes or weeks - until `submit_decision(case_id, decision)` resumes it.
- thread_id == case_id: one LangGraph thread per case.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from langgraph.types import Command

from .agents.llm import ClaudeGateway, LLMGateway
from .config import Settings
from .contracts import (
    AcceptedExceptionFact,
    CaseInfo,
    CaseReport,
    HumanDecision,
    HumanDecisionRequest,
    IdentityLinkFact,
    MemoryItem,
    Provenance,
    System,
    TerminationEvent,
    TraceEvent,
)
from .graph import Deps, build_graph
from .observability.recorder import Recorder
from .persistence.checkpointer import Persistence
from .scripted import ScriptedLLM
from .tools import build_registry
from .tools.systems import MockSystems, ts

Progress = Callable[[dict[str, Any]], None]


@dataclass
class CaseOutcome:
    case_id: str
    status: Literal["awaiting_human", "closed"]
    decision_request: HumanDecisionRequest | None = None
    report: CaseReport | None = None
    progress: list[dict[str, Any]] = field(default_factory=list)


class AssuranceService:
    def __init__(self, *, settings: Settings, persistence: Persistence, llm: LLMGateway, systems: Any,
                 recorder: Recorder, clock: Callable[[], datetime]):
        self.settings, self.persistence, self.recorder, self.clock = settings, persistence, recorder, clock
        self.systems = systems
        deps = Deps(settings=settings, llm=llm, tools=build_registry(), systems=systems, cases=persistence.cases,
                    memory=persistence.memory, recorder=recorder)
        self.graph = build_graph(deps, persistence.checkpointer)

    @staticmethod
    def case_id_for(event: TerminationEvent) -> str:
        return f"case_{event.event_id}"

    @staticmethod
    def _config(case_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": case_id}, "recursion_limit": 100}

    async def handle_termination(self, event: TerminationEvent, on_progress: Progress | None = None) -> CaseOutcome:
        case_id = self.case_id_for(event)
        snapshot = await self.graph.aget_state(self._config(case_id))
        if snapshot.values:  # duplicate delivery: report where the existing case stands
            return await self._outcome(case_id, [])
        case = CaseInfo(case_id=case_id, employee_id=event.employee_id, terminated_at=event.terminated_at,
                        as_of=self.clock(), sla_hours=self.settings.sla_hours, trigger_event_id=event.event_id)
        return await self._run(case_id, {"case": case}, on_progress)

    async def submit_decision(self, case_id: str, decision: HumanDecision,
                              on_progress: Progress | None = None) -> CaseOutcome:
        pending = await self.pending_decision(case_id)
        if pending is None:
            raise ValueError(f"{case_id} is not waiting for a decision")
        return await self._run(case_id, Command(resume=decision.model_dump(mode="json")), on_progress)

    async def pending_decision(self, case_id: str) -> HumanDecisionRequest | None:
        snapshot = await self.graph.aget_state(self._config(case_id))
        for intr in snapshot.interrupts:
            return HumanDecisionRequest.model_validate(intr.value)
        return None

    async def events(self, case_id: str) -> list[TraceEvent]:
        return await self.persistence.cases.list_events(case_id)

    async def state(self, case_id: str) -> dict[str, Any]:
        return (await self.graph.aget_state(self._config(case_id))).values

    async def _run(self, case_id: str, inp: Any, on_progress: Progress | None) -> CaseOutcome:
        progress: list[dict[str, Any]] = []
        async for chunk in self.graph.astream(inp, self._config(case_id), stream_mode="custom"):
            progress.append(chunk)
            if on_progress:
                on_progress(chunk)
        return await self._outcome(case_id, progress)

    async def _outcome(self, case_id: str, progress: list[dict[str, Any]]) -> CaseOutcome:
        request = await self.pending_decision(case_id)
        if request is not None:
            return CaseOutcome(case_id, "awaiting_human", decision_request=request, progress=progress)
        report = (await self.state(case_id)).get("report")
        return CaseOutcome(case_id, "closed", report=report, progress=progress)


# ---------------------------------------------------------------------- demo memory
async def seed_demo_memory(memory: Any, employee_id: str = "emp_1042") -> list[MemoryItem]:
    """What earlier cases left behind for Jane Smith:

    1. In the Q3 access review her manager confirmed GitHub `jsmith-dev` is hers -> reusable link.
    2. Her AWS key had an accepted exception for a data migration that EXPIRED on 2026-09-30 ->
       must be ignored by a case evaluated as of November.
    """
    items = [
        MemoryItem(memory_id="mem_q3_github_link", subject=employee_id, system=System.GITHUB, account_id="jsmith-dev",
                   valid_from=ts("2026-09-15T14:00:00"),
                   fact=IdentityLinkFact(note="Personal GitHub login used for work; confirmed by manager"),
                   provenance=Provenance(source="human_decision", decided_by="priya.raman (manager)",
                                         case_id="case_2026q3_review", decided_at=ts("2026-09-15T14:00:00"))),
        MemoryItem(memory_id="mem_aws_migration_exception", subject=employee_id, system=System.AWS,
                   account_id="jane.smith", valid_from=ts("2026-06-01T00:00:00"), valid_until=ts("2026-09-30T23:59:59"),
                   fact=AcceptedExceptionFact(justification="Long-lived key needed for the warehouse migration",
                                              owner="data-platform lead"),
                   provenance=Provenance(source="human_decision", decided_by="security.lead", case_id="case_2026q2_review",
                                         decided_at=ts("2026-06-01T09:00:00"))),
    ]
    for m in items:
        await memory.put(m)
    return items


def build_service(settings: Settings, persistence: Persistence, *, offline: bool = False, systems: Any = None,
                  clock: Callable[[], datetime] | None = None) -> AssuranceService:
    """offline=True swaps Claude for the deterministic ScriptedLLM (no API key needed)."""
    recorder = Recorder(persistence.cases)
    systems = systems or MockSystems()
    llm: LLMGateway = ScriptedLLM(recorder) if offline else ClaudeGateway(settings, recorder)
    return AssuranceService(settings=settings, persistence=persistence, llm=llm, systems=systems, recorder=recorder,
                            clock=clock or (lambda: systems.now))
