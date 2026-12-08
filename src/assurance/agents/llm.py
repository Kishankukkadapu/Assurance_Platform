"""Claude gateway: the only module that talks to the Anthropic API.

- Supervisor: stateless structured-output calls (`messages.parse`) to create or revise the
  plan. Each call is built fresh from typed state, so no conversation history is carried.
- Specialists: one call per tool-loop iteration. Each specialist run is its own append-only
  conversation; content (thinking, tool_use, fallback blocks) is passed back unchanged.

Every call is recorded as an LLM_CALL event; the Anthropic SDK also emits its own
OpenTelemetry span per call, nested under our agent span.
"""

from __future__ import annotations

import time
from typing import Any, Protocol, TypeVar

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from ..config import Settings
from ..contracts import AgentName, EventType, LLMCallPayload
from ..observability.recorder import Recorder

T = TypeVar("T", bound=BaseModel)

# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
_FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMGateway(Protocol):
    async def structured(self, *, purpose: str, system: str, prompt: str, output_type: type[T],
                         case_id: str) -> T | None:
        """Supervisor call. None if the model refused or produced nothing parseable."""

    async def step(self, *, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
                   case_id: str, agent: AgentName, step_id: str, handoff_id: str, run_id: str,
                   iteration: int) -> Any:
        """One specialist loop iteration. Returns an Anthropic BetaMessage."""


class ClaudeGateway:
    def __init__(self, settings: Settings, recorder: Recorder, client: AsyncAnthropic | None = None):
        self.settings = settings
        self.recorder = recorder
        self.client = client or AsyncAnthropic(
            max_retries=3,
            open_telemetry={"traces": {"content_mode": "content" if settings.trace_content else "metadata_only"}},
        )

    def _client(self, case_id: str) -> AsyncAnthropic:
        # Tags the SDK's spans with gen_ai.conversation.id (case ids are opaque; never put PII here).
        return self.client.with_options(open_telemetry={**self.client.open_telemetry, "conversation_id": case_id})

    async def structured(self, *, purpose, system, prompt, output_type, case_id):
        t0 = time.perf_counter()
        resp = await self._client(case_id).messages.parse(
            model=self.settings.supervisor_model,
            max_tokens=16000,
            # Stable instructions first (cached); volatile case state in the user turn.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.settings.supervisor_effort},
            output_format=output_type,
        )
        await self._record(resp, self.settings.supervisor_model, t0, case_id, AgentName.SUPERVISOR, purpose)
        if resp.stop_reason != "end_turn":
            return None
        return resp.parsed_output

    async def step(self, *, system, tools, messages, case_id, agent, step_id, handoff_id, run_id, iteration):
        model = self.settings.specialist_model
        kwargs: dict[str, Any] = dict(
            model=model, max_tokens=16000, system=system, tools=tools, messages=messages,
            output_config={"effort": self.settings.specialist_effort},
            cache_control={"type": "ephemeral"},  # auto-cache the growing loop prefix
        )
        if model in _FALLBACK_MODELS:
            # On a safety decline the API re-runs the request on a fallback model inside the same call.
            kwargs.update(betas=[_FALLBACK_BETA], fallbacks="default")
        t0 = time.perf_counter()
        resp = await self._client(case_id).beta.messages.create(**kwargs)
        await self._record(resp, model, t0, case_id, agent, "step", step_id=step_id, handoff_id=handoff_id,
                           run_id=run_id, iteration=iteration)
        return resp

    async def _record(self, resp: Any, requested_model: str, t0: float, case_id: str, agent: AgentName,
                      purpose: str, *, step_id: str | None = None, handoff_id: str | None = None,
                      run_id: str | None = None, iteration: int = 0) -> None:
        u = resp.usage
        stop_details = getattr(resp, "stop_details", None)
        await self.recorder.emit(EventType.LLM_CALL, case_id, agent=agent, step_id=step_id, handoff_id=handoff_id,
                                 run_id=run_id, payload=LLMCallPayload(
            purpose=purpose, model=resp.model, requested_model=requested_model,
            request_id=getattr(resp, "_request_id", None), stop_reason=resp.stop_reason,
            input_tokens=u.input_tokens, output_tokens=u.output_tokens,
            cache_read_input_tokens=u.cache_read_input_tokens or 0,
            cache_creation_input_tokens=u.cache_creation_input_tokens or 0,
            latency_ms=int((time.perf_counter() - t0) * 1000), iteration=iteration,
            refusal_category=getattr(stop_details, "category", None) if resp.stop_reason == "refusal" else None))
