"""Deterministic evaluation helpers. Date math and list comparison are code, not model output:
the Control Tester calls these and reasons about the facts they return."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from ..contracts import EvidenceRecord, System

ACCOUNT_KEYS = {System.IDP: ("accounts", "login"), System.GITHUB: ("members", "login"),
                System.AWS: ("users", "user_name")}


def _iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def find_account(record: EvidenceRecord, account_id: str) -> dict[str, Any] | None:
    keys = ACCOUNT_KEYS.get(record.system)
    if keys is None or not isinstance(record.snapshot, dict):
        return None
    list_key, id_key = keys
    return next((a for a in record.snapshot.get(list_key, []) if a.get(id_key) == account_id), None)


def mentions(record: EvidenceRecord, text: str) -> bool:
    return text.lower() in json.dumps(record.snapshot, default=str).lower()


@dataclass
class AccountState:
    system: str
    account_id: str
    present_in_evidence: bool
    active: bool
    removed_at: datetime | None
    last_activity_at: datetime | None
    access_key_ids: list[str]


def account_state(record: EvidenceRecord, account_id: str) -> AccountState:
    acct = find_account(record, account_id)
    if acct is None:  # absent from a full listing = no longer has access; removal time unknown
        return AccountState(record.system.value, account_id, False, False, None, None, [])
    if record.system == System.IDP:
        return AccountState("idp", account_id, True, acct["status"] != "DEPROVISIONED",
                            _iso(acct.get("deactivated_at")), _iso(acct.get("last_login_at")), [])
    if record.system == System.GITHUB:
        return AccountState("github", account_id, True, True, None, _iso(acct.get("last_active_at")), [])
    keys = acct.get("access_keys", [])
    active = acct.get("console_login_enabled", False) or any(k["status"] == "Active" for k in keys)
    removed = [_iso(k["deactivated_at"]) for k in keys if k.get("deactivated_at")]
    used = [_iso(k["last_used_at"]) for k in keys if k.get("last_used_at")]
    return AccountState("aws", account_id, True, active, None if active or not removed else max(removed),
                        max(used) if used else None, [k["key_id"] for k in keys])


def hours(a: datetime, b: datetime) -> float:
    return round((b - a).total_seconds() / 3600, 1)


def deprovisioning_facts(*, state: AccountState, terminated_at: datetime, as_of: datetime, sla_hours: int,
                         activity_events: list[dict[str, Any]] | None) -> dict[str, Any]:
    facts: dict[str, Any] = {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in asdict(state).items()}
    facts.update(terminated_at=terminated_at.isoformat(), as_of=as_of.isoformat(), sla_hours=sla_hours)
    if state.active:
        facts.update(access_removed=False, within_sla=False,
                     hours_since_termination_still_active=hours(terminated_at, as_of))
    elif state.removed_at:
        h = hours(terminated_at, state.removed_at)
        facts.update(access_removed=True, hours_to_removal=h, within_sla=h <= sla_hours)
    else:
        facts.update(access_removed=True, within_sla=None,
                     note="removed, but the removal time is not in this evidence")
    after = state.last_activity_at is not None and state.last_activity_at > terminated_at
    facts["activity_after_termination"] = after
    if after:
        facts["hours_after_termination_of_last_activity"] = hours(terminated_at, state.last_activity_at)
    if activity_events is not None:
        facts["activity_events_after_termination"] = [
            e for e in activity_events if _iso(e["time"]) and _iso(e["time"]) > terminated_at]
    elif after and state.access_key_ids:
        facts["detail_needed"] = (
            f"last_used_at shows use after termination but not what was done. Request AWS key activity events "
            f"for {', '.join(state.access_key_ids)} between {terminated_at.isoformat()} and {as_of.isoformat()}.")
    return facts
