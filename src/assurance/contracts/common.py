"""Primitives shared by every contract."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = "1.0"


def utcnow() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    """Prefixed IDs (`ev_3f2a…`, `ho_…`) make logs and SQL rows self-describing."""
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class AgentName(StrEnum):
    SUPERVISOR = "supervisor"
    EVIDENCE_COLLECTOR = "evidence_collector"
    CONTROL_TESTER = "control_tester"
    REMEDIATION_COORDINATOR = "remediation_coordinator"
    HUMAN = "human"
    SYSTEM = "system"  # deterministic graph nodes (executor, report builder)


class SpecialistName(StrEnum):
    """Agents the supervisor may hand work to."""

    EVIDENCE_COLLECTOR = "evidence_collector"
    CONTROL_TESTER = "control_tester"
    REMEDIATION_COORDINATOR = "remediation_coordinator"


class System(StrEnum):
    """Source systems in scope for the access-removal control."""

    HR = "hr"
    IDP = "idp"
    GITHUB = "github"
    AWS = "aws"
    TICKETING = "ticketing"


class Contract(BaseModel):
    """Base for anything that crosses an agent boundary or is persisted.

    frozen: once sent, a contract is a fact; change means a new object (`model_copy(update=…)`).
    extra="forbid": a field nobody declared is a bug, not data.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
