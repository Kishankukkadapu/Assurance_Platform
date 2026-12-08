"""One call site for "an agent decided or did something": a TraceEvent row in the decision
log (durable, SQL-queryable) plus the same fact as a span event (timeline view).
The trace_id on every row joins the two."""

from __future__ import annotations

import logging
from typing import Any

from opentelemetry import trace
from pydantic import BaseModel

from ..contracts import AgentName, EventType, TraceEvent
from .tracing import current_ids

log = logging.getLogger("assurance.events")


class Recorder:
    def __init__(self, store: Any):  # persistence.store.CaseStore
        self.store = store

    async def emit(self, type: EventType, case_id: str, *, agent: AgentName | None = None,
                   payload: BaseModel | dict[str, Any] | None = None, step_id: str | None = None,
                   handoff_id: str | None = None, run_id: str | None = None) -> TraceEvent:
        body = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else (payload or {})
        trace_id, span_id = current_ids()
        event = TraceEvent(type=type, case_id=case_id, agent=agent, step_id=step_id, handoff_id=handoff_id,
                           run_id=run_id, trace_id=trace_id, span_id=span_id, payload=body)
        trace.get_current_span().add_event(type.value, {
            k: (v if isinstance(v, (str, bool, int, float)) else str(v)) for k, v in body.items() if v is not None})
        try:
            await self.store.append_event(event)
        except Exception:  # the decision log must never break the case
            log.exception("failed to persist trace event %s", event.event_id)
        return event
