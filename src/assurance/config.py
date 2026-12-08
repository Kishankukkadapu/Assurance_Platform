from __future__ import annotations

from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="ASSURANCE_", extra="ignore")

    # Planning and replanning: short structured outputs -> Haiku.
    # Specialists: multi-step tool loops with judgement -> Sonnet.
    supervisor_model: str = "claude-haiku-5-5"
    supervisor_effort: Effort = "medium"
    specialist_model: str = "claude-sonnet-5-5"
    specialist_effort: Effort = "medium"

    # Guardrails
    max_dispatches: int = 12  # specialist runs per case
    max_revisions: int = 4  # plan revisions per case
    max_tool_iterations: int = 12  # Claude calls inside one specialist run

    sla_hours: int = 24

    database_url: str | None = None  # empty -> in-memory

    otel_exporter: Literal["none", "console", "otlp", "azure"] = "none"
    otlp_endpoint: str | None = None
    applicationinsights_connection_string: str | None = Field(
        default=None,
        validation_alias=AliasChoices("APPLICATIONINSIGHTS_CONNECTION_STRING",
                                      "ASSURANCE_APPLICATIONINSIGHTS_CONNECTION_STRING"),
    )
    trace_content: bool = False
    service_name: str = "assurance-platform"
