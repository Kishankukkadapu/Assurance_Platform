# Assurance Platform

Multi-agent control assurance on LangGraph and Claude. The first workflow is the **leaver check**:

> When someone leaves, do they lose access everywhere, on time - and can we prove it?

An HR termination event opens a case. A **Supervisor** writes a typed plan; three specialists carry it out
through typed handoffs:

| Agent | Does | Never does |
|---|---|---|
| Supervisor | writes and revises the plan | call tools, see tool chatter |
| Evidence Collector | pulls HR, IdP, GitHub, AWS, ticket data; links accounts to the person | judge pass/fail |
| Control Tester | tests timely removal, post-termination activity, ticket accuracy | collect evidence |
| Remediation Coordinator | proposes fixes, opens tickets | change a system (a human approves; code executes) |

## Try it

```bash
uv venv && uv pip install -e ".[dev]"
assurance-demo --offline            # scripted model, no API key; you approve the fixes
assurance-demo --offline --auto --trace
assurance-demo                      # with Claude (ANTHROPIC_API_KEY)
pytest                              # 29 tests, < 1s
```

The demo scenario (Jane Smith, emp_1042) is designed to exercise every capability:

- **Multi-step planning**: plan v1 is collect -> test -> remediate.
- **Replanning**: the tester sees the AWS key was used after termination but not *what* was done. It returns
  `needs_evidence`, the Supervisor adds collect + re-test steps (plan v2), and remediation waits for them.
- **Memory**: GitHub `jsmith-dev` ("J Smith", no email) is linked because her manager confirmed it in last
  quarter's review. An accepted exception for her AWS key **expired** on 2026-09-30, so it is ignored.
- **Temporal reasoning**: every judgement is made `as_of` the case date - SLA hours, activity after
  termination, memory validity.
- **Exception handling**: the CloudTrail API times out once (retry). Tests also cover it staying down
  (`scope_limited` conclusion) and the planner returning nothing usable (default plan).
- **Human in the loop**: the graph pauses (`interrupt`) for each remediation approval or identity confirmation,
  for as long as it takes. Decisions can write long-term memory (confirmed links, time-boxed risk acceptances).
- **Evidence provenance**: tools capture every snapshot with a SHA-256 hash; agents can only cite evidence ids
  the case collected, and every citation is re-verified.
- **Event-driven, idempotent**: the case id derives from the HR event id, so a redelivered event never opens a
  second case.

## Layout

```
src/assurance/
  contracts/     typed data: case, evidence, findings, plan, memory, human decisions, handoffs, trace events
  state.py       LangGraph shared state + keyed-upsert reducers
  plan_engine.py validate plans, apply revisions (all-or-nothing), pick the next ready step
  graph.py       nodes: intake, supervisor, 3 specialists, human_review, execute_actions, finalize
  service.py     event in -> case out; submit_decision(); demo memory seed
  agents/        Claude gateway, supervisor prompts, specialist tool loop, agent cards
  tools/         14 strict-schema tools + mock HR/IdP/GitHub/AWS/ticketing
  persistence/   Postgres schema, case store, memory store, checkpointer wiring
  observability/ OpenTelemetry setup + decision-log recorder
  scripted.py    deterministic offline model (tests and --offline)
  cli.py         assurance-demo
```

Design notes: [docs/assurance-design.md](docs/assurance-design.md).

## Configuration

See [.env.example](.env.example). Leave `ASSURANCE_DATABASE_URL` empty for in-memory; point it at Azure Database
for PostgreSQL Flexible Server to persist checkpoints, case records, memory and the decision log.
