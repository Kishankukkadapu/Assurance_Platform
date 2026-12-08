"""Evidence with provenance, and identity links that cite it.

Rule: an agent never writes evidence. Evidence is created by the tool layer from the
system's raw response, hashed at collection time, and stored once. Agents pass around
`EvidenceRef`s and cite `evidence_id`s; anyone can re-verify the hash later.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import Field, model_validator

from .common import AgentName, Contract, System, new_id, utcnow


def content_hash(snapshot: Any) -> str:
    canonical = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


class EvidenceRef(Contract):
    """What travels in state and handoffs: enough to cite, not the payload."""

    evidence_id: str
    system: System
    query: str
    collected_at: datetime
    content_hash: str
    summary: str


class EvidenceRecord(Contract):
    """The stored artifact. `snapshot` is the system's response, unmodified."""

    evidence_id: str = Field(default_factory=lambda: new_id("ev"))
    case_id: str
    system: System
    query: str  # what was asked, in the system's terms
    collected_at: datetime = Field(default_factory=utcnow)
    collected_by: AgentName
    run_id: str | None = None
    content_hash: str
    summary: str
    snapshot: Any

    @classmethod
    def capture(cls, *, case_id: str, system: System, query: str, snapshot: Any, summary: str,
                collected_by: AgentName, run_id: str | None) -> EvidenceRecord:
        return cls(case_id=case_id, system=system, query=query, snapshot=snapshot, summary=summary,
                   collected_by=collected_by, run_id=run_id, content_hash=content_hash(snapshot))

    def verify(self) -> bool:
        return content_hash(self.snapshot) == self.content_hash

    def ref(self) -> EvidenceRef:
        return EvidenceRef(evidence_id=self.evidence_id, system=self.system, query=self.query,
                           collected_at=self.collected_at, content_hash=self.content_hash, summary=self.summary)


class LinkSource(StrEnum):
    RULE = "rule"  # exact match on a strong attribute (email)
    MEMORY = "memory"  # a human confirmed this link in an earlier case
    HUMAN = "human"  # a human confirmed it in this case


class IdentityLink(Contract):
    """"Account X in system Y belongs to employee Z" - and why we believe it."""

    employee_id: str
    system: System
    account_id: str
    matched_on: list[Literal["email", "username", "name", "tag", "memory"]]
    source: LinkSource
    evidence_id: str | None = None
    memory_id: str | None = None

    @model_validator(mode="after")
    def _cites_something(self) -> IdentityLink:
        if self.evidence_id is None and self.memory_id is None:
            raise ValueError("an identity link must cite evidence_id or memory_id")
        if self.source == LinkSource.MEMORY and self.memory_id is None:
            raise ValueError("source=memory requires memory_id")
        return self

    @property
    def key(self) -> tuple[str, str]:
        return (self.system.value, self.account_id)
