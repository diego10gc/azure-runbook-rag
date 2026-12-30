"""OpenTelemetry export of the per-request trace. Off unless an endpoint is configured.

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318        any OTLP/HTTP collector (Jaeger, Grafana, ...)
    APPLICATIONINSIGHTS_CONNECTION_STRING=InstrumentationKey=...   Azure Monitor

Needs `pip install ".[otel]"`. The packages are imported only when export is on, so the service runs without them.
Spans carry ids, statuses, counts and timings, never the question, the answer or an exception message.
"""
from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider

OTLP_VARS = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
AZURE_VAR = "APPLICATIONINSIGHTS_CONNECTION_STRING"


def _is_set(name: str) -> bool:
    return bool(os.getenv(name, "").strip())


def tracing_from_env() -> Tracing | None:
    """Tracing to every configured backend, or None. Configured but not installed is an error, not a silent no-op."""
    otlp, azure = any(map(_is_set, OTLP_VARS)), _is_set(AZURE_VAR)
    if not (otlp or azure):
        return None
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # Attributes passed here would win over the standard variables, so only fill the name in if nobody set it.
        named = _is_set("OTEL_SERVICE_NAME") or "service.name=" in os.getenv("OTEL_RESOURCE_ATTRIBUTES", "")
        provider = TracerProvider(resource=Resource.create({} if named else {"service.name": "azure-runbook-rag"}))
        exporters = []
        if otlp:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            exporters.append(OTLPSpanExporter())
        if azure:
            from azure.monitor.opentelemetry.exporter import AzureMonitorTraceExporter

            # No retry files: failed batches would pile up on a container disk and be sent again by a later run.
            exporters.append(AzureMonitorTraceExporter(tracer_provider=provider, disable_offline_storage=True))
    except ImportError as e:
        raise RuntimeError(f'Trace export is configured but cannot be loaded ({e}). Run: pip install ".[otel]"') from e

    for exporter in exporters:
        provider.add_span_processor(BatchSpanProcessor(exporter))  # a background thread: requests never wait for it
    return Tracing(provider)


class Tracing:
    def __init__(self, provider: TracerProvider):
        self.provider = provider
        self.tracer = provider.get_tracer("runbook_rag")

    def shutdown(self) -> None:
        """Send what is still queued. Without this, scaling to zero loses the last few seconds of spans."""
        self.provider.shutdown()

    @contextmanager
    def request(self, name: str, headers: Mapping[str, str]) -> Iterator[None]:
        """The span of one HTTP request, continuing the caller's trace if it sent a W3C `traceparent`."""
        from opentelemetry.trace import SpanKind
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        parent = TraceContextTextMapPropagator().extract(dict(headers))
        method, _, route = name.partition(" ")
        with self.span(name, context=parent, kind=SpanKind.SERVER):
            self.annotate({"http.request.method": method, "http.route": route})
            try:
                yield
            except Exception as e:
                self.annotate({"http.response.status_code": getattr(e, "status_code", 500)})
                raise
            self.annotate({"http.response.status_code": 200})

    @contextmanager
    def span(self, name: str, **options) -> Iterator[None]:
        from opentelemetry.trace import Status, StatusCode

        # Both defaults would export the exception message, and a provider error can quote the prompt.
        with self.tracer.start_as_current_span(
            name, record_exception=False, set_status_on_exception=False, **options
        ) as span:
            try:
                yield
            except Exception as e:
                span.set_attribute("error.type", type(e.__cause__ or e).__name__)
                span.set_status(Status(StatusCode.ERROR))
                raise

    def annotate(self, attributes: Mapping[str, object]) -> None:
        """Add attributes to the current span; None values are left out."""
        from opentelemetry.trace import get_current_span

        get_current_span().set_attributes({k: v for k, v in attributes.items() if v is not None})

    def trace_id(self) -> str:
        from opentelemetry.trace import get_current_span

        return f"{get_current_span().get_span_context().trace_id:032x}"
