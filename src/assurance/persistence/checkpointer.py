"""Wiring: one Postgres pool serves the LangGraph checkpointer, the case store and memory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from ..contracts import CHECKPOINT_TYPES
from .memory import InMemoryMemoryStore, MemoryStore, PostgresMemoryStore
from .store import CaseStore, InMemoryCaseStore, PostgresCaseStore


def serializer() -> JsonPlusSerializer:
    # Checkpoints hold our Pydantic contracts; only these classes may be revived from storage.
    return JsonPlusSerializer(allowed_msgpack_modules=list(CHECKPOINT_TYPES))


@dataclass
class Persistence:
    checkpointer: BaseCheckpointSaver
    cases: CaseStore
    memory: MemoryStore


@asynccontextmanager
async def open_persistence(database_url: str | None) -> AsyncIterator[Persistence]:
    if not database_url:
        yield Persistence(InMemorySaver(serde=serializer()), InMemoryCaseStore(), InMemoryMemoryStore())
        return

    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import AsyncConnectionPool

    # autocommit + prepare_threshold=0: required by AsyncPostgresSaver, and safe behind the
    # PgBouncer built into Azure Database for PostgreSQL Flexible Server.
    async with AsyncConnectionPool(
        conninfo=database_url, max_size=10, open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    ) as pool:
        saver = AsyncPostgresSaver(pool, serde=serializer())
        await saver.setup()
        cases = PostgresCaseStore(pool)
        await cases.setup()
        yield Persistence(saver, cases, PostgresMemoryStore(pool))
