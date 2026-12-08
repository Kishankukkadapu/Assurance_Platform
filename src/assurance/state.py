"""Typed shared state for one case.

What goes in: anything the next node needs to decide or the report needs to cite -
as *references* (EvidenceRef, ids), never raw system payloads.
What stays out: tool chatter, model thinking, evidence snapshots (they live in the
evidence store, addressed by id).

Collections use keyed upsert reducers so re-testing or re-linking replaces an entry
instead of duplicating it, and a re-run node can't double-append.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any, TypedDict, TypeVar

from .contracts import (
    CaseInfo,
    CaseReport,
    ControlTestResult,
    EvidenceRef,
    Finding,
    HandoffRecord,
    HandoffRequest,
    HandoffResult,
    HumanDecision,
    HumanDecisionRequest,
    IdentityLink,
    Plan,
    RemediationAction,
)

T = TypeVar("T")


def upsert_by(key: Callable[[Any], Any]) -> Callable[[list[T] | None, list[T] | None], list[T]]:
    def reducer(left: list[T] | None, right: list[T] | None) -> list[T]:
        merged = {key(x): x for x in (left or [])}
        for x in right or []:
            merged[key(x)] = x  # later wins; insertion order of first appearance is kept
        return list(merged.values())

    return reducer


class CaseState(TypedDict, total=False):
    case: CaseInfo
    plan: Plan | None

    # Case knowledge (keyed upserts)
    evidence: Annotated[list[EvidenceRef], upsert_by(lambda e: e.evidence_id)]
    identities: Annotated[list[IdentityLink], upsert_by(lambda i: i.key)]
    test_results: Annotated[list[ControlTestResult], upsert_by(lambda r: r.test_id)]
    findings: Annotated[list[Finding], upsert_by(lambda f: f.finding_id)]
    decisions: Annotated[list[HumanDecision], upsert_by(lambda d: d.request_id)]

    # Control flow (overwritten by the node that owns them)
    active_request: HandoffRequest | None
    last_result: HandoffResult | None  # consumed by the supervisor (may trigger a revision)
    handoffs: list[HandoffRecord]
    pending_requests: list[HumanDecisionRequest]  # queue for the human_review node
    approved_actions: list[RemediationAction]  # queue for the executor
    dispatch_count: int
    revision_count: int
    report: CaseReport | None
