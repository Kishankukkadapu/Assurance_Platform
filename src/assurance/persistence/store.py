"""Case store: everything that explains one case (not LangGraph checkpoints, not memory).

Writes are idempotent (ON CONFLICT / keyed dicts): LangGraph re-runs a node after a crash
or when a paused case resumes.
"""

from __future__ import annotations

from datetime import datetime
from importlib import resources
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..contracts import (
    CaseInfo,
    CaseReport,
    EvidenceRecord,
    HandoffRequest,
    HandoffResult,
    HumanDecision,
    HumanDecisionRequest,
    Plan,
    TraceEvent,
    utcnow,
)


class AgentRunRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    run_id: str
    handoff_id: str
    case_id: str
    agent: str
    model: str
    status: str
    iterations: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    transcript: list[dict[str, Any]] = Field(default_factory=list)
    started_at: datetime
    ended_at: datetime = Field(default_factory=utcnow)


class CaseStore(Protocol):
    async def open_case(self, case: CaseInfo) -> bool: ...  # False if the trigger event already opened one
    async def close_case(self, report: CaseReport) -> None: ...
    async def save_plan(self, plan: Plan) -> None: ...
    async def save_evidence(self, record: EvidenceRecord) -> None: ...
    async def get_evidence(self, evidence_id: str) -> EvidenceRecord | None: ...
    async def handoff_started(self, request: HandoffRequest) -> None: ...
    async def handoff_completed(self, result: HandoffResult) -> None: ...
    async def save_run(self, run: AgentRunRecord) -> None: ...
    async def decision_requested(self, request: HumanDecisionRequest) -> None: ...
    async def decision_recorded(self, decision: HumanDecision) -> None: ...
    async def append_event(self, event: TraceEvent) -> None: ...
    async def list_events(self, case_id: str) -> list[TraceEvent]: ...


class InMemoryCaseStore:
    def __init__(self) -> None:
        self.cases: dict[str, dict[str, Any]] = {}
        self.plans: dict[tuple[str, int], Plan] = {}
        self.evidence: dict[str, EvidenceRecord] = {}
        self.handoffs: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, AgentRunRecord] = {}
        self.decisions: dict[str, dict[str, Any]] = {}
        self.events: dict[str, TraceEvent] = {}

    async def open_case(self, case: CaseInfo) -> bool:
        if any(c["case"].trigger_event_id == case.trigger_event_id and cid != case.case_id
               for cid, c in self.cases.items()):
            return False
        self.cases.setdefault(case.case_id, {"case": case, "report": None})
        return True

    async def close_case(self, report: CaseReport) -> None:
        self.cases[report.case_id]["report"] = report

    async def save_plan(self, plan: Plan) -> None:
        self.plans[(plan.plan_id, plan.version)] = plan

    async def save_evidence(self, record: EvidenceRecord) -> None:
        self.evidence.setdefault(record.evidence_id, record)

    async def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        return self.evidence.get(evidence_id)

    async def handoff_started(self, request: HandoffRequest) -> None:
        self.handoffs.setdefault(request.handoff_id, {"request": request, "result": None})

    async def handoff_completed(self, result: HandoffResult) -> None:
        self.handoffs[result.handoff_id]["result"] = result

    async def save_run(self, run: AgentRunRecord) -> None:
        self.runs[run.run_id] = run

    async def decision_requested(self, request: HumanDecisionRequest) -> None:
        self.decisions.setdefault(request.request_id, {"request": request, "decision": None})

    async def decision_recorded(self, decision: HumanDecision) -> None:
        self.decisions[decision.request_id]["decision"] = decision

    async def append_event(self, event: TraceEvent) -> None:
        self.events.setdefault(event.event_id, event)

    async def list_events(self, case_id: str) -> list[TraceEvent]:
        return sorted((e for e in self.events.values() if e.case_id == case_id), key=lambda e: e.created_at)


def _j(model: BaseModel | Any) -> Any:
    from psycopg.types.json import Jsonb

    return Jsonb(model.model_dump(mode="json") if isinstance(model, BaseModel) else model)


class PostgresCaseStore:
    """psycopg 3 async implementation; shares its pool with the checkpointer and memory store."""

    def __init__(self, pool: Any):
        self.pool = pool

    async def setup(self) -> None:
        ddl = resources.files(__package__).joinpath("schema.sql").read_text()
        async with self.pool.connection() as conn:
            # prepare=False: the pool sets prepare_threshold=0 (for PgBouncer), and a prepared
            # statement can't hold the several commands schema.sql contains.
            await conn.execute(ddl, prepare=False)

    async def _exec(self, sql: str, params: tuple) -> int:
        async with self.pool.connection() as conn:
            cur = await conn.execute(sql, params)
            return cur.rowcount

    async def open_case(self, c: CaseInfo) -> bool:
        await self._exec(
            """INSERT INTO cases (id, kind, employee_id, terminated_at, as_of, trigger_event_id)
               VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING""",
            (c.case_id, c.kind.value, c.employee_id, c.terminated_at, c.as_of, c.trigger_event_id))
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT id FROM cases WHERE trigger_event_id = %s", (c.trigger_event_id,))
            row = await cur.fetchone()
        return row is not None and (row["id"] if isinstance(row, dict) else row[0]) == c.case_id

    async def close_case(self, r: CaseReport) -> None:
        await self._exec("UPDATE cases SET status='closed', conclusion=%s, report=%s, closed_at=now() WHERE id=%s",
                         (r.conclusion.value, _j(r), r.case_id))

    async def save_plan(self, p: Plan) -> None:
        await self._exec(
            """INSERT INTO plans (plan_id, version, case_id, plan) VALUES (%s, %s, %s, %s)
               ON CONFLICT (plan_id, version) DO UPDATE SET plan = EXCLUDED.plan, updated_at = now()""",
            (p.plan_id, p.version, p.case_id, _j(p)))

    async def save_evidence(self, e: EvidenceRecord) -> None:
        await self._exec(
            """INSERT INTO evidence (id, case_id, system, query, collected_at, collected_by, run_id, content_hash,
                                     summary, snapshot)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
            (e.evidence_id, e.case_id, e.system.value, e.query, e.collected_at, e.collected_by.value, e.run_id,
             e.content_hash, e.summary, _j(e.snapshot)))

    async def get_evidence(self, evidence_id: str) -> EvidenceRecord | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """SELECT id AS evidence_id, case_id, system, query, collected_at, collected_by, run_id,
                          content_hash, summary, snapshot FROM evidence WHERE id = %s""", (evidence_id,))
            row = await cur.fetchone()
        return EvidenceRecord.model_validate(dict(row)) if row else None

    async def handoff_started(self, r: HandoffRequest) -> None:
        await self._exec(
            """INSERT INTO handoffs (id, case_id, step_id, plan_version, to_agent, objective, request, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
            (r.handoff_id, r.case.case_id, r.step_id, r.plan_version, r.to_agent.value, r.objective, _j(r),
             r.created_at))

    async def handoff_completed(self, r: HandoffResult) -> None:
        await self._exec("UPDATE handoffs SET status=%s, result=%s, completed_at=%s WHERE id=%s",
                         (r.status.value, _j(r), r.created_at, r.handoff_id))

    async def save_run(self, run: AgentRunRecord) -> None:
        await self._exec(
            """INSERT INTO agent_runs (id, handoff_id, case_id, agent, model, status, iterations, input_tokens,
                                       output_tokens, cache_read_tokens, transcript, started_at, ended_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
            (run.run_id, run.handoff_id, run.case_id, run.agent, run.model, run.status, run.iterations,
             run.input_tokens, run.output_tokens, run.cache_read_tokens, _j(run.transcript), run.started_at,
             run.ended_at))

    async def decision_requested(self, r: HumanDecisionRequest) -> None:
        await self._exec(
            """INSERT INTO human_decisions (request_id, case_id, kind, request, status, requested_at)
               VALUES (%s, %s, %s, %s, 'pending', %s) ON CONFLICT (request_id) DO NOTHING""",
            (r.request_id, r.case_id, r.kind.value, _j(r), r.created_at))

    async def decision_recorded(self, d: HumanDecision) -> None:
        await self._exec(
            """UPDATE human_decisions SET status='decided', verdict=%s, decided_by=%s, decision=%s, decided_at=%s
               WHERE request_id=%s""",
            (d.verdict.value, d.decided_by, _j(d), d.decided_at, d.request_id))

    async def append_event(self, e: TraceEvent) -> None:
        await self._exec(
            """INSERT INTO trace_events (id, case_id, type, agent, step_id, handoff_id, run_id, trace_id, span_id,
                                         payload, created_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING""",
            (e.event_id, e.case_id, e.type.value, e.agent.value if e.agent else None, e.step_id, e.handoff_id,
             e.run_id, e.trace_id, e.span_id, _j(e.payload), e.created_at))

    async def list_events(self, case_id: str) -> list[TraceEvent]:
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """SELECT id AS event_id, type, case_id, agent, step_id, handoff_id, run_id, trace_id, span_id,
                          payload, created_at FROM trace_events WHERE case_id = %s ORDER BY created_at""",
                (case_id,))
            rows = await cur.fetchall()
        return [TraceEvent.model_validate(dict(r)) for r in rows]
