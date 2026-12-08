-- Application tables (Azure Database for PostgreSQL Flexible Server).
-- LangGraph's checkpoint tables are created separately by AsyncPostgresSaver.setup().
--
-- Three different jobs, three different stores:
--   checkpoints (LangGraph)  resume THIS case: graph state after every node, human-decision pauses.
--   case tables below        explain THIS case: plan versions, evidence, handoffs, runs, decisions, log.
--   memories                 inform the NEXT case: typed, attributable, time-bound facts.

CREATE TABLE IF NOT EXISTS cases (
    id               TEXT PRIMARY KEY,
    kind             TEXT NOT NULL,
    employee_id      TEXT NOT NULL,
    terminated_at    TIMESTAMPTZ NOT NULL,
    as_of            TIMESTAMPTZ NOT NULL,
    trigger_event_id TEXT NOT NULL UNIQUE,      -- the same HR event never opens two cases
    status           TEXT NOT NULL DEFAULT 'open',
    conclusion       TEXT,
    report           JSONB,
    opened_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    closed_at        TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS cases_employee_idx ON cases (employee_id, opened_at DESC);

CREATE TABLE IF NOT EXISTS plans (                -- one row per plan version: the plan's history
    plan_id     TEXT NOT NULL,
    version     INT  NOT NULL,
    case_id     TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    plan        JSONB NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (plan_id, version)
);

CREATE TABLE IF NOT EXISTS evidence (
    id            TEXT PRIMARY KEY,
    case_id       TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    system        TEXT NOT NULL,
    query         TEXT NOT NULL,
    collected_at  TIMESTAMPTZ NOT NULL,
    collected_by  TEXT NOT NULL,
    run_id        TEXT,
    content_hash  TEXT NOT NULL,                -- sha256 of the canonical snapshot; re-verifiable
    summary       TEXT NOT NULL,
    snapshot      JSONB NOT NULL                -- the system's response, unmodified
);
CREATE INDEX IF NOT EXISTS evidence_case_idx ON evidence (case_id, collected_at);

CREATE TABLE IF NOT EXISTS handoffs (
    id            TEXT PRIMARY KEY,
    case_id       TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    step_id       TEXT NOT NULL,
    plan_version  INT  NOT NULL,
    to_agent      TEXT NOT NULL,
    objective     TEXT NOT NULL,
    request       JSONB NOT NULL,
    status        TEXT,
    result        JSONB,
    created_at    TIMESTAMPTZ NOT NULL,
    completed_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS handoffs_case_idx ON handoffs (case_id, created_at);

CREATE TABLE IF NOT EXISTS agent_runs (
    id                 TEXT PRIMARY KEY,
    handoff_id         TEXT NOT NULL REFERENCES handoffs(id) ON DELETE CASCADE,
    case_id            TEXT NOT NULL,
    agent              TEXT NOT NULL,
    model              TEXT NOT NULL,
    status             TEXT NOT NULL,
    iterations         INT  NOT NULL,
    input_tokens       INT  NOT NULL DEFAULT 0,
    output_tokens      INT  NOT NULL DEFAULT 0,
    cache_read_tokens  INT  NOT NULL DEFAULT 0,
    transcript         JSONB NOT NULL,          -- the agent's private Claude conversation (tool chatter)
    started_at         TIMESTAMPTZ NOT NULL,
    ended_at           TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS human_decisions (
    request_id    TEXT PRIMARY KEY,
    case_id       TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
    kind          TEXT NOT NULL,
    request       JSONB NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('pending', 'decided')),
    verdict       TEXT,
    decided_by    TEXT,
    decision      JSONB,
    requested_at  TIMESTAMPTZ NOT NULL,
    decided_at    TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS human_decisions_pending_idx ON human_decisions (status, requested_at);

CREATE TABLE IF NOT EXISTS memories (
    id             TEXT PRIMARY KEY,
    kind           TEXT NOT NULL,
    subject        TEXT NOT NULL,               -- employee_id
    system         TEXT,
    account_id     TEXT,
    fact           JSONB NOT NULL,
    provenance     JSONB NOT NULL,              -- who decided, in which case, citing which evidence
    valid_from     TIMESTAMPTZ NOT NULL,
    valid_until    TIMESTAMPTZ,
    superseded_by  TEXT REFERENCES memories(id),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS memories_lookup_idx ON memories (subject, kind, system, account_id);

CREATE TABLE IF NOT EXISTS trace_events (
    id          TEXT PRIMARY KEY,
    case_id     TEXT NOT NULL,
    type        TEXT NOT NULL,
    agent       TEXT,
    step_id     TEXT,
    handoff_id  TEXT,
    run_id      TEXT,
    trace_id    TEXT,
    span_id     TEXT,
    payload     JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS trace_events_case_idx ON trace_events (case_id, created_at);
CREATE INDEX IF NOT EXISTS trace_events_trace_idx ON trace_events (trace_id);
