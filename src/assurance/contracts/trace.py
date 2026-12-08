"""Decision-log events (persisted, SQL-queryable) - mirrored as OpenTelemetry span events."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .common import AgentName, new_id, utcnow


class EventType(StrEnum):
    CASE_OPENED = "case.opened"
    PLAN_CREATED = "plan.created"
    PLAN_REVISED = "plan.revised"
    STEP_DISPATCHED = "step.dispatched"
    HANDOFF_COMPLETED = "handoff.completed"
    LLM_CALL = "llm.call"
    TOOL_CALL = "tool.call"
    EVIDENCE_COLLECTED = "evidence.collected"
    MEMORY_RECALLED = "memory.recalled"
    MEMORY_WRITTEN = "memory.written"
    HUMAN_DECISION_REQUESTED = "human.requested"
    HUMAN_DECISION_RECORDED = "human.decided"
    ACTION_EXECUTED = "action.executed"
    GUARDRAIL = "guardrail.triggered"
    CASE_CLOSED = "case.closed"


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMCallPayload(Payload):
    purpose: str  # plan | revise | step
    model: str
    requested_model: str
    request_id: str | None
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    latency_ms: int
    iteration: int = 0
    refusal_category: str | None = None


class ToolCallPayload(Payload):
    tool_name: str
    tool_use_id: str
    arguments: dict[str, Any]
    ok: bool
    result_preview: str
    latency_ms: int


class TraceEvent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(default_factory=lambda: new_id("te"))
    type: EventType
    case_id: str
    agent: AgentName | None = None
    step_id: str | None = None
    handoff_id: str | None = None
    run_id: str | None = None
    trace_id: str | None = None  # OpenTelemetry trace id: joins this row to the trace backend
    span_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utcnow)
