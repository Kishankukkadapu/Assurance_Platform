"""Tool contracts and the per-run context tools work in.

Tools are where provenance is enforced:
- read tools capture raw responses as hashed EvidenceRecords (the model never writes evidence);
- write-ish tools (link, record result, propose) validate every cited evidence_id / memory_id
  and produce typed artifacts into RunArtifacts, which become the HandoffResult.
Specialists have no tool that changes a source system; changes run only in the executor
node after a human approves.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from anthropic import transform_schema
from pydantic import BaseModel, ConfigDict, ValidationError

from ..contracts import (
    AgentName,
    CaseInfo,
    ControlTestResult,
    EventType,
    EvidenceRecord,
    Finding,
    HandoffRequest,
    HumanDecisionRequest,
    IdentityLink,
    System,
)


class ToolError(Exception):
    """Expected, model-visible failure. Returned as an is_error tool_result the model can act on."""


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class RunArtifacts:
    evidence: dict[str, EvidenceRecord] = field(default_factory=dict)
    identities: dict[tuple[str, str], IdentityLink] = field(default_factory=dict)
    results: dict[str, ControlTestResult] = field(default_factory=dict)
    findings: dict[str, Finding] = field(default_factory=dict)
    human_requests: list[HumanDecisionRequest] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class ToolContext:
    case: CaseInfo
    request: HandoffRequest
    agent: AgentName
    run_id: str
    systems: Any  # MockSystems or real clients
    cases: Any  # CaseStore
    memory: Any  # MemoryStore
    recorder: Any  # Recorder
    artifacts: RunArtifacts
    progress: Callable[[str], None]

    # ---- evidence ----
    def known_evidence_ids(self) -> set[str]:
        return {e.evidence_id for e in self.request.evidence} | set(self.artifacts.evidence)

    async def evidence(self, evidence_id: str) -> EvidenceRecord:
        if evidence_id not in self.known_evidence_ids():
            raise ToolError(f"Unknown evidence_id {evidence_id}. Cite only evidence collected in this case.")
        rec = self.artifacts.evidence.get(evidence_id) or await self.cases.get_evidence(evidence_id)
        if rec is None or not rec.verify():
            raise ToolError(f"Evidence {evidence_id} failed integrity verification.")
        return rec

    async def all_evidence(self, system: System | None = None) -> list[EvidenceRecord]:
        recs = [await self.evidence(eid) for eid in sorted(self.known_evidence_ids())]
        return sorted((r for r in recs if system is None or r.system == system), key=lambda r: r.collected_at)

    async def capture(self, system: System, query: str, snapshot: Any, summary: str) -> EvidenceRecord:
        rec = EvidenceRecord.capture(case_id=self.case.case_id, system=system, query=query, snapshot=snapshot,
                                     summary=summary, collected_by=self.agent, run_id=self.run_id)
        await self.cases.save_evidence(rec)
        self.artifacts.evidence[rec.evidence_id] = rec
        await self.recorder.emit(EventType.EVIDENCE_COLLECTED, self.case.case_id, agent=self.agent,
                                 step_id=self.request.step_id, handoff_id=self.request.handoff_id, run_id=self.run_id,
                                 payload={"evidence_id": rec.evidence_id, "system": system.value, "query": query,
                                          "content_hash": rec.content_hash})
        return rec

    # ---- identity ----
    def identity(self, system: System, account_id: str) -> IdentityLink | None:
        key = (system.value, account_id)
        return self.artifacts.identities.get(key) or next(
            (i for i in self.request.identities if i.key == key), None)


Handler = Callable[[Any, ToolContext], Awaitable[Any]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Handler
    progress: str | None = None

    def to_api(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "input_schema": transform_schema(self.input_model), "strict": True}

    def parse_input(self, raw: dict[str, Any]) -> BaseModel:
        try:
            return self.input_model.model_validate(raw)
        except ValidationError as e:
            raise ToolError(f"Invalid arguments for {self.name}: {e.errors(include_url=False)}") from e


class ToolRegistry:
    def __init__(self, specs: Sequence[ToolSpec]):
        self._specs = {s.name: s for s in specs}
        if len(self._specs) != len(specs):
            raise ValueError("duplicate tool names")

    def get(self, name: str) -> ToolSpec:
        if name in self._specs:
            return self._specs[name]
        for key, spec in self._specs.items():  # tolerate case-only mismatches
            if key.lower() == name.lower():
                return spec
        raise ToolError(f"Unknown tool '{name}'. Available: {sorted(self._specs)}")

    def subset(self, names: Sequence[str]) -> list[ToolSpec]:
        return [self._specs[n] for n in names]

    def names(self) -> list[str]:
        return list(self._specs)


def render_result(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump_json()
    return json.dumps(value, default=str, sort_keys=True)
