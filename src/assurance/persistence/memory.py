"""Memory store: typed, attributable, time-bound facts reused across cases.

`recall()` always takes `as_of` and returns both what may be relied on and what was
ignored (expired / superseded), so an agent can say *why* it didn't use something.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol

from ..contracts import MemoryItem, MemoryKind, Recall, System


def _identity(m: MemoryItem) -> tuple:
    """Two memories with the same identity describe the same fact; the newer supersedes the older."""
    if m.kind == MemoryKind.PRIOR_FINDING:
        return (m.kind, m.subject, m.fact.finding_id)
    return (m.kind, m.subject, m.system, m.account_id)


class MemoryStore(Protocol):
    async def put(self, item: MemoryItem) -> MemoryItem: ...
    async def get(self, memory_id: str) -> MemoryItem | None: ...
    async def recall(self, subject: str, *, as_of: datetime, kind: MemoryKind | None = None,
                     system: System | None = None, account_id: str | None = None) -> Recall: ...


def _matches(m: MemoryItem, subject: str, kind, system, account_id) -> bool:
    return (m.subject == subject and (kind is None or m.kind == kind)
            and (system is None or m.system == system) and (account_id is None or m.account_id == account_id))


class InMemoryMemoryStore:
    def __init__(self) -> None:
        self.items: dict[str, MemoryItem] = {}

    async def put(self, item: MemoryItem) -> MemoryItem:
        if item.memory_id in self.items:
            return self.items[item.memory_id]
        for mid, m in list(self.items.items()):
            if m.superseded_by is None and _identity(m) == _identity(item):
                self.items[mid] = m.model_copy(update={"superseded_by": item.memory_id})
        self.items[item.memory_id] = item
        return item

    async def get(self, memory_id: str) -> MemoryItem | None:
        return self.items.get(memory_id)

    async def recall(self, subject, *, as_of, kind=None, system=None, account_id=None) -> Recall:
        hits = [m for m in self.items.values() if _matches(m, subject, kind, system, account_id)]
        return Recall(as_of=as_of, valid=[m for m in hits if m.is_valid(as_of)],
                      ignored=[m for m in hits if not m.is_valid(as_of)])


class PostgresMemoryStore:
    def __init__(self, pool: Any):
        self.pool = pool

    async def put(self, item: MemoryItem) -> MemoryItem:
        from psycopg.types.json import Jsonb

        async with self.pool.connection() as conn, conn.transaction():
            cur = await conn.execute(
                """INSERT INTO memories (id, kind, subject, system, account_id, fact, provenance, valid_from,
                                         valid_until) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                   ON CONFLICT (id) DO NOTHING""",
                (item.memory_id, item.kind.value, item.subject, item.system.value if item.system else None,
                 item.account_id, Jsonb(item.fact.model_dump(mode="json")),
                 Jsonb(item.provenance.model_dump(mode="json")), item.valid_from, item.valid_until))
            if cur.rowcount == 0:
                return item
            if item.kind == MemoryKind.PRIOR_FINDING:
                await conn.execute(
                    """UPDATE memories SET superseded_by=%s WHERE kind=%s AND subject=%s AND id<>%s
                       AND superseded_by IS NULL AND fact->>'finding_id' = %s""",
                    (item.memory_id, item.kind.value, item.subject, item.memory_id, item.fact.finding_id))
            else:
                await conn.execute(
                    """UPDATE memories SET superseded_by=%s WHERE kind=%s AND subject=%s AND id<>%s
                       AND superseded_by IS NULL AND system IS NOT DISTINCT FROM %s
                       AND account_id IS NOT DISTINCT FROM %s""",
                    (item.memory_id, item.kind.value, item.subject, item.memory_id,
                     item.system.value if item.system else None, item.account_id))
        return item

    @staticmethod
    def _row(r: dict) -> MemoryItem:
        return MemoryItem.model_validate({
            "memory_id": r["id"], "subject": r["subject"], "system": r["system"], "account_id": r["account_id"],
            "fact": r["fact"], "provenance": r["provenance"], "valid_from": r["valid_from"],
            "valid_until": r["valid_until"], "superseded_by": r["superseded_by"]})

    async def get(self, memory_id: str) -> MemoryItem | None:
        async with self.pool.connection() as conn:
            cur = await conn.execute("SELECT * FROM memories WHERE id = %s", (memory_id,))
            row = await cur.fetchone()
        return self._row(row) if row else None

    async def recall(self, subject, *, as_of, kind=None, system=None, account_id=None) -> Recall:
        # psycopg dumps Enum members by *name*; pass plain values.
        kind = kind.value if kind is not None else None
        system = system.value if system is not None else None
        async with self.pool.connection() as conn:
            cur = await conn.execute(
                """SELECT * FROM memories WHERE subject = %s
                   AND (%s::text IS NULL OR kind = %s) AND (%s::text IS NULL OR system = %s)
                   AND (%s::text IS NULL OR account_id = %s) ORDER BY created_at""",
                (subject, kind, kind, system, system, account_id, account_id))
            rows = await cur.fetchall()
        hits = [self._row(r) for r in rows]
        return Recall(as_of=as_of, valid=[m for m in hits if m.is_valid(as_of)],
                      ignored=[m for m in hits if not m.is_valid(as_of)])
