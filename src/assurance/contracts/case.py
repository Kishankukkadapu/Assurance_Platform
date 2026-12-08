"""What starts a case, and the case's fixed facts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field

from .common import Contract, System, new_id, utcnow


class TerminationEvent(Contract):
    """Emitted by the HR system when an employee leaves. Starts a leaver check."""

    event_id: str = Field(default_factory=lambda: new_id("evt"))
    employee_id: str
    terminated_at: datetime
    source: System = System.HR
    received_at: datetime = Field(default_factory=utcnow)


class CaseKind(StrEnum):
    LEAVER_CHECK = "leaver_check"


class CaseInfo(Contract):
    """Immutable facts every agent in the case works from.

    `as_of` pins the point in time the case evaluates. Every temporal judgement
    ("removed within SLA", "used after termination", "exception still valid") is made
    against it, so re-running the case later gives the same answer.
    """

    case_id: str = Field(default_factory=lambda: new_id("case"))
    kind: CaseKind = CaseKind.LEAVER_CHECK
    employee_id: str
    terminated_at: datetime
    as_of: datetime
    sla_hours: int = 24
    systems: list[System] = Field(default_factory=lambda: list(System))
    trigger_event_id: str
