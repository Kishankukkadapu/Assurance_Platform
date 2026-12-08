"""OpenTelemetry setup.

Span tree for one case (each resume after a human decision is its own `case.resume` trace):

    case                                  (assurance.case_id)
    ├── agent.supervisor                  (gen_ai.agent.name=supervisor, hop)
    │   └── anthropic.messages.create     <- emitted by the Anthropic SDK itself
    ├── agent.evidence_collector          (step_id, handoff_id, run_id, status)
    │   ├── anthropic.messages.create
    │   ├── tool.list_aws_iam_users        (gen_ai.tool.name, ok)
    │   └── anthropic.messages.create
    ├── agent.supervisor
    └── ...

Exporters: console (dev), OTLP/HTTP (Jaeger, Langfuse, Grafana, Datadog...), or Azure Monitor
(Application Insights). All the same spans; only the destination changes.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode

from ..config import Settings

TRACER_NAME = "assurance"


def setup_tracing(settings: Settings) -> TracerProvider | None:
    if settings.otel_exporter == "none":
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
    if settings.otel_exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    elif settings.otel_exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otlp_endpoint)))
    elif settings.otel_exporter == "azure":
        from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter

        if not settings.applicationinsights_connection_string:
            raise ValueError("APPLICATIONINSIGHTS_CONNECTION_STRING is required for the azure exporter")
        provider.add_span_processor(
            BatchSpanProcessor(
                AzureMonitorTraceExporter(connection_string=settings.applicationinsights_connection_string)
            )
        )
    # Register before the first Claude call so the Anthropic SDK's spans use this provider.
    trace.set_tracer_provider(provider)
    return provider


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME)


def _clean(attrs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None:
            continue
        out[k] = v if isinstance(v, (str, bool, int, float)) else str(v)
    return out


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Span]:
    with tracer().start_as_current_span(name, attributes=_clean(attrs)) as s:
        try:
            yield s
        except Exception as e:
            s.record_exception(e)
            s.set_status(Status(StatusCode.ERROR, str(e)))
            raise


def set_attrs(s: Span, **attrs: Any) -> None:
    s.set_attributes(_clean(attrs))


def current_ids() -> tuple[str | None, str | None]:
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return None, None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
