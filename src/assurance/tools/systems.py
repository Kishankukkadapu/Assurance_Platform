"""Mock source systems: HR, identity provider, GitHub, AWS IAM, ticketing.

The scenario: Jane Smith (emp_1042), Data Engineer, terminated 2026-11-20 17:00 UTC.
The check runs as of 2026-11-23 09:00 UTC. Planted problems:

- IdP: deprovisioned 2h after termination                          -> pass
- GitHub: `jsmith-dev` ("J Smith", no email) still an org member,
  active after termination. Name is ambiguous (there's also a Jane Smyth);
  a human confirmed the link in the Q3 access review                -> memory, exception
- AWS: IAM user `jane.smith`, access key still Active, last used
  ~34h after termination. An accepted exception exists for this key
  but EXPIRED on 2026-09-30                                         -> memory ignored, exception
- AWS key activity API times out on the first call                  -> retry / replanning
- Ticket OPS-881 "offboarding complete" closed 2026-11-21 while
  GitHub and AWS access remained                                    -> exception

Replace with real clients behind the same method names.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from typing import Any


def ts(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


TERMINATED_AT = ts("2026-11-20T17:00:00")
AS_OF = ts("2026-11-23T09:00:00")


class SystemUnavailable(Exception):
    pass


EMPLOYEES = {
    "emp_1042": {"employee_id": "emp_1042", "name": "Jane Smith", "email": "jane.smith@northwind.test",
                 "title": "Data Engineer", "manager_id": "emp_1001", "status": "terminated",
                 "hired_at": "2023-03-01", "terminated_at": "2026-11-20T17:00:00Z"},
    "emp_1043": {"employee_id": "emp_1043", "name": "Jane Smyth", "email": "jane.smyth@northwind.test",
                 "title": "Product Designer", "manager_id": "emp_1001", "status": "active",
                 "hired_at": "2024-06-10", "terminated_at": None},
    "emp_1001": {"employee_id": "emp_1001", "name": "Priya Raman", "email": "priya.raman@northwind.test",
                 "title": "Engineering Manager", "manager_id": None, "status": "active",
                 "hired_at": "2021-01-04", "terminated_at": None},
}

IDP_ACCOUNTS = [
    {"login": "jane.smith@northwind.test", "display_name": "Jane Smith", "status": "DEPROVISIONED",
     "deactivated_at": "2026-11-20T19:05:00Z", "last_login_at": "2026-11-20T16:41:00Z"},
    {"login": "jane.smyth@northwind.test", "display_name": "Jane Smyth", "status": "ACTIVE",
     "deactivated_at": None, "last_login_at": "2026-11-22T14:02:00Z"},
    {"login": "priya.raman@northwind.test", "display_name": "Priya Raman", "status": "ACTIVE",
     "deactivated_at": None, "last_login_at": "2026-11-23T08:15:00Z"},
]

GITHUB_MEMBERS = [
    {"login": "jsmith-dev", "name": "J Smith", "email": None, "role": "member",
     "joined_at": "2023-03-08T10:00:00Z", "last_active_at": "2026-11-21T22:14:00Z"},
    {"login": "jsmyth", "name": "Jane Smyth", "email": "jane.smyth@northwind.test", "role": "member",
     "joined_at": "2024-06-12T09:00:00Z", "last_active_at": "2026-11-22T15:30:00Z"},
    {"login": "priya-r", "name": "Priya Raman", "email": "priya.raman@northwind.test", "role": "admin",
     "joined_at": "2021-01-05T09:00:00Z", "last_active_at": "2026-11-23T07:50:00Z"},
]

AWS_USERS = [
    {"user_name": "jane.smith", "tags": {"email": "jane.smith@northwind.test", "team": "data"},
     "console_login_enabled": False,
     "access_keys": [{"key_id": "AKIAEXAMPLEJS01", "status": "Active", "created_at": "2024-01-15T12:00:00Z",
                      "last_used_at": "2026-11-22T03:14:00Z", "deactivated_at": None}]},
    {"user_name": "jane.smyth", "tags": {"email": "jane.smyth@northwind.test", "team": "design"},
     "console_login_enabled": True,
     "access_keys": [{"key_id": "AKIAEXAMPLEJY07", "status": "Active", "created_at": "2025-02-01T12:00:00Z",
                      "last_used_at": "2026-11-22T16:00:00Z", "deactivated_at": None}]},
    {"user_name": "svc-reporting", "tags": {"owner": "data-platform"}, "console_login_enabled": False,
     "access_keys": [{"key_id": "AKIAEXAMPLESR02", "status": "Active", "created_at": "2025-05-01T12:00:00Z",
                      "last_used_at": "2026-11-23T02:00:00Z", "deactivated_at": None}]},
]

AWS_KEY_EVENTS = {
    "AKIAEXAMPLEJS01": [
        {"time": "2026-11-19T02:00:00Z", "event_name": "GetObject", "resource": "s3://finance-exports/daily/",
         "source_ip": "10.20.4.11"},
        {"time": "2026-11-22T03:12:00Z", "event_name": "ListBuckets", "resource": "*", "source_ip": "203.0.113.50"},
        {"time": "2026-11-22T03:14:00Z", "event_name": "GetObject",
         "resource": "s3://finance-exports/2026-11/payroll.csv", "source_ip": "203.0.113.50"},
    ],
}

TICKETS = [
    {"ticket_id": "OPS-881", "title": "Offboard Jane Smith (emp_1042)", "status": "Closed",
     "created_at": "2026-11-20T17:30:00Z", "closed_at": "2026-11-21T10:00:00Z", "assignee": "it-ops",
     "resolution": "Access removed from Okta, GitHub and AWS."},
]


def _iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


class MockSystems:
    """`aws_activity_failures`: how many key-activity calls time out before one succeeds."""

    def __init__(self, *, aws_activity_failures: int = 1, now: datetime = AS_OF):
        self.now = now
        self.employees = deepcopy(EMPLOYEES)
        self.idp = deepcopy(IDP_ACCOUNTS)
        self.github = deepcopy(GITHUB_MEMBERS)
        self.aws = deepcopy(AWS_USERS)
        self.events = deepcopy(AWS_KEY_EVENTS)
        self.tickets = deepcopy(TICKETS)
        self.aws_activity_failures = aws_activity_failures
        self.calls: list[str] = []

    # ---- read APIs (Evidence Collector) ----
    async def hr_get_employee(self, employee_id: str) -> dict[str, Any] | None:
        self.calls.append(f"hr.get:{employee_id}")
        return deepcopy(self.employees.get(employee_id))

    async def idp_search(self, query: str) -> list[dict[str, Any]]:
        self.calls.append(f"idp.search:{query}")
        q = query.lower()
        return [deepcopy(a) for a in self.idp if q in a["login"].lower() or q in a["display_name"].lower()]

    async def github_members(self) -> list[dict[str, Any]]:
        self.calls.append("github.members")
        return deepcopy(self.github)

    async def aws_users(self) -> list[dict[str, Any]]:
        self.calls.append("aws.users")
        return deepcopy(self.aws)

    async def aws_key_activity(self, key_id: str, start: datetime, end: datetime) -> list[dict[str, Any]]:
        self.calls.append(f"aws.activity:{key_id}")
        if self.aws_activity_failures > 0:
            self.aws_activity_failures -= 1
            raise SystemUnavailable("AWS CloudTrail lookup timed out after 30s")
        return [deepcopy(e) for e in self.events.get(key_id, []) if start <= _iso(e["time"]) <= end]

    async def tickets_search(self, query: str) -> list[dict[str, Any]]:
        self.calls.append(f"tickets.search:{query}")
        q = query.lower()
        return [deepcopy(t) for t in self.tickets if q in t["title"].lower() or q in t["ticket_id"].lower()]

    # ---- write APIs (executor only, after human approval). Idempotent. ----
    async def github_remove_member(self, login: str) -> dict[str, Any]:
        self.github = [m for m in self.github if m["login"] != login]
        return {"login": login, "member": False, "checked_at": self.now.isoformat()}

    async def aws_deactivate_key(self, key_id: str) -> dict[str, Any]:
        for u in self.aws:
            for k in u["access_keys"]:
                if k["key_id"] == key_id:
                    if k["status"] != "Inactive":
                        k.update(status="Inactive", deactivated_at=self.now.isoformat())
                    return {"user_name": u["user_name"], **deepcopy(k)}
        raise KeyError(key_id)

    async def idp_disable(self, login: str) -> dict[str, Any]:
        for a in self.idp:
            if a["login"] == login:
                if a["status"] != "DEPROVISIONED":
                    a.update(status="DEPROVISIONED", deactivated_at=self.now.isoformat())
                return deepcopy(a)
        raise KeyError(login)

    async def tickets_create(self, title: str, body: str, priority: str) -> dict[str, Any]:
        t = {"ticket_id": f"SEC-{100 + len(self.tickets)}", "title": title, "status": "Open",
             "priority": priority, "body": body, "created_at": self.now.isoformat()}
        self.tickets.append(t)
        return deepcopy(t)
