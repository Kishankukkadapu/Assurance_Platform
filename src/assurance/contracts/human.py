"""Human-in-the-loop: typed requests out, typed decisions back."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import Field, model_validator

from .common import Contract, SpecialistName, System, new_id, utcnow
from .evidence import IdentityLink


class RemediationKind(StrEnum):
    REMOVE_GITHUB_MEMBERSHIP = "remove_github_membership"
    DEACTIVATE_AWS_ACCESS_KEY = "deactivate_aws_access_key"
    DISABLE_IDP_ACCOUNT = "disable_idp_account"


REMEDIATION_SYSTEM = {
    RemediationKind.REMOVE_GITHUB_MEMBERSHIP: System.GITHUB,
    RemediationKind.DEACTIVATE_AWS_ACCESS_KEY: System.AWS,
    RemediationKind.DISABLE_IDP_ACCOUNT: System.IDP,
}


class RemediationAction(Contract):
    kind: RemediationKind
    system: System
    account_id: str
    target: str  # the exact thing to change, e.g. an access key id
    finding_ids: list[str] = Field(min_length=1)

    @property
    def action_key(self) -> str:
        """Idempotency key: the same change is executed at most once."""
        return f"{self.kind.value}:{self.system.value}:{self.target}"


class DecisionKind(StrEnum):
    REMEDIATION_APPROVAL = "remediation_approval"
    IDENTITY_CONFIRMATION = "identity_confirmation"


class Verdict(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    ACCEPT_RISK = "accept_risk"
    CONFIRM = "confirm"
    DENY = "deny"


ALLOWED_VERDICTS = {
    DecisionKind.REMEDIATION_APPROVAL: (Verdict.APPROVE, Verdict.REJECT, Verdict.ACCEPT_RISK),
    DecisionKind.IDENTITY_CONFIRMATION: (Verdict.CONFIRM, Verdict.DENY),
}


class HumanDecisionRequest(Contract):
    request_id: str = Field(default_factory=lambda: new_id("hdr"))
    kind: DecisionKind
    case_id: str
    question: str
    rationale: str
    requested_by: SpecialistName
    handoff_id: str
    action: RemediationAction | None = None
    identity: IdentityLink | None = None  # the proposed (unconfirmed) link
    evidence_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _payload_matches_kind(self) -> HumanDecisionRequest:
        if self.kind == DecisionKind.REMEDIATION_APPROVAL and self.action is None:
            raise ValueError("remediation_approval requires action")
        if self.kind == DecisionKind.IDENTITY_CONFIRMATION and self.identity is None:
            raise ValueError("identity_confirmation requires identity")
        return self

    @property
    def options(self) -> tuple[Verdict, ...]:
        return ALLOWED_VERDICTS[self.kind]


class HumanDecision(Contract):
    request_id: str
    verdict: Verdict
    decided_by: str
    justification: str | None = None
    risk_expires_at: datetime | None = None  # required for accept_risk: risk acceptance is time-bound
    decided_at: datetime = Field(default_factory=utcnow)

    @model_validator(mode="after")
    def _accept_risk_is_justified_and_bounded(self) -> HumanDecision:
        if self.verdict == Verdict.ACCEPT_RISK and (not self.justification or self.risk_expires_at is None):
            raise ValueError("accept_risk requires justification and risk_expires_at")
        return self
