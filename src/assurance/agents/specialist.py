"""Specialist runner: HandoffRequest -> Claude tool loop -> HandoffResult.

A hand-written loop (not the SDK tool runner) because each iteration must record usage,
stop on refusal / max_tokens, enforce the per-agent tool allowlist, and end on the
`submit_result` contract tool. The result's artifacts come from tools (RunArtifacts),
never from the model's own text.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import anthropic
from anthropic import transform_schema
from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..contracts import (
    AgentName,
    EventType,
    HandoffRequest,
    HandoffResult,
    HandoffStatus,
    SubmitResultInput,
    ToolCallPayload,
    new_id,
    utcnow,
)
from ..observability.recorder import Recorder
from ..observability.tracing import set_attrs, span
from ..persistence.store import AgentRunRecord
from ..tools import RunArtifacts, ToolContext, ToolError, ToolRegistry, render_result
from .llm import LLMGateway
from .registry import CONTRACT_RULES, AgentCard

log = logging.getLogger("assurance.specialist")

SUBMIT_TOOL = "submit_result"


def _submit_tool_def() -> dict[str, Any]:
    return {"name": SUBMIT_TOOL, "strict": True,
            "description": "Report your result to the supervisor. Call once, alone, when you are done.",
            "input_schema": transform_schema(SubmitResultInput)}


def render_request(req: HandoffRequest) -> str:
    c = req.case
    out = [
        f"<objective>{req.objective}</objective>",
        f'<case id="{c.case_id}" employee_id="{c.employee_id}" terminated_at="{c.terminated_at.isoformat()}" '
        f'as_of="{c.as_of.isoformat()}" sla_hours="{c.sla_hours}"/>',
        f"<systems_for_this_step>{', '.join(s.value for s in req.systems) or 'any'}</systems_for_this_step>",
        "<evidence>",
        *(f'  <item id="{e.evidence_id}" system="{e.system.value}" collected_at="{e.collected_at.isoformat()}">'
          f"{e.summary}</item>" for e in req.evidence),
        "</evidence>",
        "<linked_accounts>",
        *(f'  <account system="{i.system.value}" id="{i.account_id}" source="{i.source.value}" '
          f'evidence="{i.evidence_id}" memory="{i.memory_id or ""}"/>' for i in req.identities),
        "</linked_accounts>",
    ]
    if req.test_results:
        out += ["<test_results>", *(f'  <result test="{r.test_id}" outcome="{r.outcome.value}">{r.rationale}</result>'
                                    for r in req.test_results), "</test_results>"]
    if req.findings:
        out += ["<findings>", *(f'  <finding id="{f.finding_id}" severity="{f.severity.value}" status="{f.status.value}" '
                                f'evidence="{",".join(f.evidence_ids)}">{f.title}</finding>' for f in req.findings),
                "</findings>"]
    return "\n".join(out)


def _jsonable(x: Any) -> Any:
    if isinstance(x, BaseModel):
        return x.model_dump(mode="json", exclude_none=True)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _err(tool_use_id: str, msg: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": msg, "is_error": True}


class SpecialistRunner:
    def __init__(self, card: AgentCard, llm: LLMGateway, tools: ToolRegistry, *, systems: Any, cases: Any,
                 memory: Any, recorder: Recorder, settings: Settings):
        self.card = card
        self.agent = AgentName(card.name.value)
        self.llm, self.registry, self.recorder, self.settings = llm, tools, recorder, settings
        self.systems, self.cases, self.memory = systems, cases, memory
        self.allowed = set(card.tools)
        # Deterministic order -> stable prompt-cache prefix.
        self.tool_defs = [s.to_api() for s in tools.subset(card.tools)] + [_submit_tool_def()]
        self.system = f"{card.instructions}\n\n{CONTRACT_RULES}"

    async def run(self, req: HandoffRequest, progress: Callable[[str], None]) -> tuple[HandoffResult, AgentRunRecord]:
        run_id = new_id("run")
        started = utcnow()
        art = RunArtifacts()
        ctx = ToolContext(case=req.case, request=req, agent=self.agent, run_id=run_id, systems=self.systems,
                          cases=self.cases, memory=self.memory, recorder=self.recorder, artifacts=art,
                          progress=progress)
        messages: list[dict[str, Any]] = [{"role": "user", "content": render_request(req)}]
        tokens = {"in": 0, "out": 0, "cache": 0}
        result: HandoffResult | None = None
        iteration = 0

        def build(status: HandoffStatus, summary: str, **kw: Any) -> HandoffResult:
            if status == HandoffStatus.COMPLETED and art.human_requests:
                status = HandoffStatus.NEEDS_HUMAN
            return HandoffResult(
                handoff_id=req.handoff_id, run_id=run_id, step_id=req.step_id, agent=req.to_agent, status=status,
                summary=summary, evidence=[e.ref() for e in art.evidence.values()],
                identities=list(art.identities.values()), test_results=list(art.results.values()),
                findings=list(art.findings.values()), human_requests=list(art.human_requests), **kw)

        def failed(error: str) -> HandoffResult:
            return build(HandoffStatus.FAILED, f"Could not finish: {error}", error=error)

        while result is None:
            iteration += 1
            if iteration > self.settings.max_tool_iterations:
                result = failed("tool iteration limit reached")
                break
            try:
                resp = await self.llm.step(system=self.system, tools=self.tool_defs, messages=messages,
                                           case_id=req.case.case_id, agent=self.agent, step_id=req.step_id,
                                           handoff_id=req.handoff_id, run_id=run_id, iteration=iteration)
            except anthropic.APIError as e:
                log.warning("%s LLM error: %s", self.agent, e)
                result = failed(f"model API error ({type(e).__name__})")
                break
            tokens["in"] += resp.usage.input_tokens
            tokens["out"] += resp.usage.output_tokens
            tokens["cache"] += resp.usage.cache_read_input_tokens or 0

            if resp.stop_reason == "refusal":
                result = failed("the model declined this request")
                break
            if resp.stop_reason == "max_tokens":
                result = failed("response exceeded max_tokens")
                break
            messages.append({"role": "assistant", "content": resp.content})  # unchanged, incl. thinking
            if resp.stop_reason == "pause_turn":
                continue

            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                await self.recorder.emit(EventType.GUARDRAIL, req.case.case_id, agent=self.agent,
                                         step_id=req.step_id, run_id=run_id,
                                         payload={"rule": "missing_submit_result"})
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
                result = build(HandoffStatus.COMPLETED, text[:1000] or "Finished without a summary.")
                break

            submits = [t for t in tool_uses if t.name == SUBMIT_TOOL]
            others = [t for t in tool_uses if t.name != SUBMIT_TOOL]
            results = list(await asyncio.gather(*(self._run_tool(t, ctx) for t in others)))
            for t in submits:
                if others or len(submits) > 1:
                    results.append(_err(t.id, "Call submit_result alone, after you have seen your tool results."))
                    continue
                try:
                    out = SubmitResultInput.model_validate(t.input)
                    result = build(HandoffStatus(out.status), out.summary, evidence_requests=out.evidence_requests,
                                   blocked_systems=out.blocked_systems, error=out.error)
                except (ValidationError, ValueError) as e:
                    results.append(_err(t.id, f"submit_result rejected: {e}. Fix and call again."))
            if result is None:
                messages.append({"role": "user", "content": results})

        run = AgentRunRecord(run_id=run_id, handoff_id=req.handoff_id, case_id=req.case.case_id,
                             agent=self.agent.value, model=self.settings.specialist_model, status=result.status.value,
                             iterations=iteration, input_tokens=tokens["in"], output_tokens=tokens["out"],
                             cache_read_tokens=tokens["cache"], transcript=_jsonable(messages), started_at=started)
        return result, run

    async def _run_tool(self, tu: Any, ctx: ToolContext) -> dict[str, Any]:
        t0 = time.perf_counter()
        ok, content = False, ""
        with span(f"tool.{tu.name}", **{"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tu.name,
                                         "gen_ai.tool.call.id": tu.id, "gen_ai.agent.name": self.agent.value}) as s:
            try:
                spec = self.registry.get(tu.name)
                if spec.name not in self.allowed:
                    raise ToolError(f"Tool '{tu.name}' is not available to the {self.agent.value}.")
                args = spec.parse_input(tu.input)
                if spec.progress:
                    ctx.progress(spec.progress)
                content = render_result(await spec.handler(args, ctx))
                ok = True
            except ToolError as e:
                content = str(e)
            except Exception:
                log.exception("tool %s crashed", tu.name)
                content = "Internal error in this tool. Try another approach or report failure."
            set_attrs(s, **{"assurance.tool.ok": ok})
        await self.recorder.emit(EventType.TOOL_CALL, ctx.case.case_id, agent=self.agent, step_id=ctx.request.step_id,
                                 handoff_id=ctx.request.handoff_id, run_id=ctx.run_id, payload=ToolCallPayload(
                                     tool_name=tu.name, tool_use_id=tu.id, arguments=dict(tu.input), ok=ok,
                                     result_preview=content[:500],
                                     latency_ms=int((time.perf_counter() - t0) * 1000)))
        return {"type": "tool_result", "tool_use_id": tu.id, "content": content, "is_error": not ok}
