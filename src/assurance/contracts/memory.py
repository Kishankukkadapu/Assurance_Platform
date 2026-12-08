"""Long-term memory: facts that outlive one case.

Persistence (checkpoints) lets *this* case resume. Memory lets the *next* case reuse what
was settled before. Rules this module enforces:

1. Typed: each memory kind has its own schema. No free-text blobs.
2. Attributable: every item says who decided it, in which case, citing which evidence.
3. Time-bound: `valid_until`; recall is always "valid as of <date>", never "latest".
4. Written by decisions, not guesses: only human decisions and closed-case results are
   stored. An agent's unconfirmed inference never becomes memory.
5. Superseded, not overwritten: a newer fact points the old one at its replacement.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from .common import Contract, System, new_id, utcnow
from .findings import ControlRule, Severity


class MemoryKind(StrEnum):
    IDENTITY_LINK = "identity_link"
    ACCEPTED_EXCEPTION = "accepted_exception"
    PRIOR_FINDING = "prior_finding"


class IdentityLinkFact(Contract):
    kind: Literal[MemoryKind.IDENTITY_LINK] = MemoryKind.IDENTITY_LINK
    note: str = ""


class AcceptedExceptionFact(Contract):
    kind: Literal[MemoryKind.ACCEPTED_EXCEPTION] = MemoryKind.ACCEPTED_EXCEPTION
    rule: ControlRule | None = None  # None = applies to every rule for this account
    justification: str
    owner: str


class PriorFindingFact(Contract):
    kind: Literal[MemoryKind.PRIOR_FINDING] = MemoryKind.PRIOR_FINDING
    finding_id: str
    rule: ControlRule
    severity: Severity
    status_at_close: str
    title: str


MemoryFact = Annotated[IdentityLinkFact | AcceptedExceptionFact | PriorFindingFact, Field(discriminator="kind")]


class Provenance(Contract):
    source: Literal["human_decision", "case_close"]
    decided_by: str
    case_id: str
    decided_at: datetime = Field(default_factory=utcnow)
    evidence_ids: list[str] = Field(default_factory=list)
    decision_request_id: str | None = None


class MemoryItem(Contract):
    memory_id: str = Field(default_factory=lambda: new_id("mem"))
    subject: str  # employee_id
    system: System | None = None
    account_id: str | None = None
    fact: MemoryFact
    provenance: Provenance
    valid_from: datetime = Field(default_factory=utcnow)
    valid_until: datetime | None = None
    superseded_by: str | None = None

    @property
    def kind(self) -> MemoryKind:
        return self.fact.kind

    def is_valid(self, as_of: datetime) -> bool:
        return (self.superseded_by is None and self.valid_from <= as_of
                and (self.valid_until is None or as_of < self.valid_until))


class Recall(Contract):
    """Result of a memory query: what may be relied on, and what was deliberately ignored."""

    as_of: datetime
    valid: list[MemoryItem] = Field(default_factory=list)
    ignored: list[MemoryItem] = Field(default_factory=list)  # expired or superseded

    def describe_ignored(self) -> list[str]:
        out = []
        for m in self.ignored:
            why = (f"superseded by {m.superseded_by}" if m.superseded_by
                   else f"expired {m.valid_until:%Y-%m-%d}" if m.valid_until else "not yet valid")
            out.append(f"{m.memory_id} ({m.kind.value}) ignored: {why}")
        return out
