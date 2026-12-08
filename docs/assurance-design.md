# Assurance Platform - design notes

Scope: the leaver check (one control, one workflow). These notes cover the parts that make a multi-agent
system trustworthy: contracts, handoffs, typed plans, shared state, memory, persistence and observability.

## 1. The one rule

**The model proposes; code disposes.** Claude writes plans, picks tools and explains conclusions. Code
validates plans, chooses the next step, captures and hashes evidence, checks every citation, evaluates
dates, enforces approvals and executes changes. Each rule in code is something a model could get wrong and
that we never want to depend on it getting right.

## 2. Contracts (`src/assurance/contracts/`)

Every message between agents is a frozen Pydantic model with `extra="forbid"`. Validation happens at the
boundary, so a bad payload fails where it was produced, not three steps later.

| Contract | Invariant enforced by the type |
|---|---|
| `EvidenceRecord` | `content_hash` = SHA-256 of canonical JSON; `verify()` detects tampering |
| `IdentityLink` | must cite `evidence_id` or `memory_id`; `source=memory` requires the memory id |
| `ControlTestResult` | pass/exception must cite evidence; only `untested` may cite none |
| `Finding` | at least one evidence id; created only from an exception result |
| `HandoffResult` | status matches payload: `needs_evidence` -> evidence_requests, `failed` -> error |
| `HumanDecision` | `accept_risk` needs a justification **and** an expiry |
| `MemoryItem` | provenance (who, which case, which evidence) + `valid_from` / `valid_until` |

## 3. Handoffs

```
Supervisor --HandoffRequest--> Specialist --HandoffResult--> Supervisor
```

- `HandoffRequest` carries the case, the step, the objective and **references** (evidence refs, linked
  identities, results, findings) - never raw system payloads or another agent's transcript.
- The specialist ends its run by calling a `submit_result` tool (strict schema). The model only supplies
  status, summary, evidence requests and blocked systems. **Artifacts** (evidence, links, results,
  findings, human requests) are assembled from what tools actually recorded, never from model prose.
- Tool allowlists per agent (`agents/registry.py`). The coordinator cannot list GitHub members; the
  collector cannot record a test result.

## 4. Typed plans (`contracts/plan.py`, `plan_engine.py`)

- The Supervisor returns a `PlanDraft` via structured output. `plan_from_draft` rejects: duplicate ids,
  forward/unknown dependencies (so the plan is always a DAG), systems outside the case scope, testing
  before collection, more than 12 steps. Invalid -> `default_plan` + a guardrail event.
- `next_ready_step` (code) dispatches: first pending step whose dependencies are terminal.
- Revisions are ops (`add_step`, `retry_step`, `skip_step`), validated together and applied
  **all-or-nothing**, producing a new version with a `PlanRevision` record (reason, changes, triggering
  handoff). Pending steps downstream of the reporting step automatically wait for added steps - this is
  what stops remediation running before the re-test.
- Invalid or missing revision -> deterministic `fallback_revision`. Budgets: `max_revisions`,
  `max_dispatches`, per-step `MAX_ATTEMPTS`.

## 5. Shared state (`state.py`)

The LangGraph state holds what the next node needs to decide and what the report must cite.

- Knowledge collections use **keyed upsert** reducers (evidence by id, identities by (system, account),
  results by test id, findings by finding id). A re-test replaces a result instead of appending a duplicate.
- Control-flow fields (`active_request`, `last_result`, `pending_requests`, `approved_actions`) are
  overwritten by the node that owns them.
- Not in state: tool chatter, thinking, evidence snapshots. Those go to `agent_runs` and `evidence` tables,
  addressed by id.

## 6. Memory vs persistence

Three stores, three jobs:

| Store | Answers | Lifetime |
|---|---|---|
| LangGraph checkpoints | "where is this case?" - resume after a crash or a week-long human wait | per case |
| Case tables (`cases`, `plans`, `evidence`, `handoffs`, `agent_runs`, `human_decisions`, `trace_events`) | "why did this case conclude X?" | audit retention |
| `memories` | "what do earlier cases tell this one?" | until expired or superseded |

Memory rules:

- **Written only by humans or case close.** A confirmed identity link and a time-boxed risk acceptance come
  from `human_review`; prior findings come from `finalize`. Agents never write memory directly.
- **Typed facts** (`identity_link`, `accepted_exception`, `prior_finding`) with provenance.
- **Superseded, not overwritten**, so history stays explainable.
- **Recalled as of the case date.** `recall()` returns `valid` and `ignored` (expired/superseded) - and the
  ignored list is logged, because "we deliberately did not rely on the expired exception" is itself evidence.
- **Re-checked at use.** `link_identity` and `record_test_result` re-validate any memory id the model cites.

## 7. Human in the loop

`human_review` calls `interrupt()` with a `HumanDecisionRequest`. The case sits in the checkpointer until
`AssuranceService.submit_decision()` resumes it. The verdict is validated against the request kind (a
`confirm` on a remediation is rejected and asked again). Approved actions go to `execute_actions`, the only
node that changes a source system; actions are idempotent (`action_key`) and leave post-change evidence.

## 8. Observability

- OpenTelemetry spans: `agent.<name>` -> `tool.<name>` (+ the Anthropic SDK's own LLM spans), exportable to
  Azure Monitor / OTLP.
- Decision log: `TraceEvent` rows (`plan.created`, `plan.revised`, `step.dispatched`, `memory.recalled`,
  `human.decided`, `guardrail.triggered`, ...), each with the OTel `trace_id` so SQL rows join to traces.
- `assurance-demo --trace` prints the decision log.

## 9. Not yet

Real HR/IdP/GitHub/AWS clients; a quarterly access-review workflow; live Claude and Azure Postgres runs.
