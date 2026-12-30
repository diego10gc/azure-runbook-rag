"""OpenTelemetry export, checked with the real SDK and exporters against in-memory and local HTTP sinks."""
import gzip
import json
import logging
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode

from runbook_rag import api
from runbook_rag.config import Settings
from runbook_rag.pipeline import RagPipeline
from runbook_rag.tracing import Tracing, tracing_from_env
from tests.fakes import FakeGenerator

QUESTION = "terraform force-unlock state lock"
ENV = ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "APPLICATIONINSIGHTS_CONNECTION_STRING")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def spans(monkeypatch):
    """Spans of the app, collected in memory. Returned as {name: span} on call."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(api, "tracing_from_env", lambda: Tracing(provider))
    return lambda: {s.name: s for s in exporter.get_finished_spans()}


@pytest.fixture
def client(index):
    """Starts the app (and so its tracing) when entered, after the test has set the environment."""
    def make(generator=None, **settings):
        pipe = RagPipeline(index, generator or FakeGenerator(), Settings(**{"min_similarity": 0, **settings}))
        api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
        return TestClient(api.app, raise_server_exceptions=False)

    yield make
    api.app.dependency_overrides.clear()


class FailingGenerator(FakeGenerator):
    def generate(self, question, hits, prompt_version):
        raise RuntimeError(f"provider rejected: {question}")


@pytest.fixture
def sink():
    """A local HTTP server that accepts any POST and keeps (path, body)."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append((self.path, body))
            answer = b""
            if "track" in self.path:
                n = len(json.loads(body))
                answer = json.dumps({"itemsReceived": n, "itemsAccepted": n, "errors": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()


# --- what a trace looks like


def test_each_stage_is_a_child_of_the_request_span(client, spans):
    with client() as c:
        assert c.post("/ask", json={"question": QUESTION}, headers={"X-Request-ID": "req-42"}).status_code == 200
    got = spans()
    assert set(got) == {"POST /ask", "rag.retrieve", "rag.generate", "rag.validate"}
    root = got.pop("POST /ask")
    assert root.kind is SpanKind.SERVER and root.parent is None
    assert all(s.parent.span_id == root.context.span_id for s in got.values())
    assert root.attributes["rag.request_id"] == "req-42"
    assert root.attributes["rag.status"] == "answered"
    assert root.attributes["http.response.status_code"] == 200
    assert got["rag.generate"].attributes["gen_ai.usage.input_tokens"] == 100


def test_a_caller_trace_is_continued(client, spans):
    parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    with client() as c:
        c.post("/ask", json={"question": QUESTION}, headers={"traceparent": parent})
    root = spans()["POST /ask"]
    assert f"{root.context.trace_id:032x}" == "0af7651916cd43dd8448eb211c80319c"
    assert f"{root.parent.span_id:016x}" == "b7ad6b7169203331"


def test_a_gated_question_has_no_generate_span(client, spans):
    with client(min_similarity=1.1) as c:
        c.post("/ask", json={"question": QUESTION})
    got = spans()
    assert set(got) == {"POST /ask", "rag.retrieve"}
    assert got["POST /ask"].attributes["rag.abstained_by"] == "gate"


def test_log_line_carries_the_trace_id(client, spans, caplog):
    with client() as c, caplog.at_level(logging.INFO, logger="runbook_rag"):
        c.post("/ask", json={"question": QUESTION})
    fields = next(r for r in caplog.records if r.getMessage() == "ask").fields
    assert fields["trace_id"] == f"{spans()['POST /ask'].context.trace_id:032x}"


# --- what must not be in it


def test_question_and_answer_text_never_leave(client, spans):
    with client() as c:
        answer = c.post("/ask", json={"question": QUESTION}).json()["answer"]
    assert len(spans()) == 4
    dump = "".join(s.to_json() for s in spans().values())
    assert QUESTION not in dump and answer[:40] not in dump


def test_a_failure_exports_its_type_but_not_its_message(client, spans):
    # Provider errors can quote the prompt; OpenTelemetry records message and stack trace unless told not to.
    with client(FailingGenerator()) as c:
        assert c.post("/ask", json={"question": QUESTION}).status_code == 500
    got = spans()
    for name in ("POST /ask", "rag.generate"):
        assert got[name].status.status_code is StatusCode.ERROR
        assert got[name].attributes["error.type"] == "RuntimeError"
    assert got["POST /ask"].attributes["http.response.status_code"] == 500
    assert QUESTION not in "".join(s.to_json() for s in got.values())


# --- switching it on


def test_off_by_default_and_when_blank(monkeypatch):
    assert tracing_from_env() is None
    monkeypatch.setenv("APPLICATIONINSIGHTS_CONNECTION_STRING", " ")
    assert tracing_from_env() is None


def test_asking_for_export_without_the_packages_stops_startup(client, monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)
    with pytest.raises(RuntimeError, match=r"\[otel\]"), client():
        pass


def test_otlp_spans_arrive_by_the_time_the_app_has_stopped(client, sink, monkeypatch):
    url, received = sink
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", url)
    with client() as c:
        c.post("/ask", json={"question": QUESTION})
    ((path, body),) = received
    assert path == "/v1/traces"
    (resource,) = ExportTraceServiceRequest.FromString(body).resource_spans
    assert {s.name for scope in resource.scope_spans for s in scope.spans} == {
        "POST /ask", "rag.retrieve", "rag.generate", "rag.validate"}
    service = {a.key: a.value.string_value for a in resource.resource.attributes}["service.name"]
    assert service == "azure-runbook-rag"


@pytest.fixture
def azure(monkeypatch):
    """Point the Azure exporter at a URL, without the calls it makes to Microsoft about itself."""
    for own_telemetry in ("STATSBEAT_DISABLED_ALL", "SDKSTATS_DISABLED", "CONTROLPLANE_DISABLED"):
        monkeypatch.setenv(f"APPLICATIONINSIGHTS_{own_telemetry}", "true")
    return lambda url: monkeypatch.setenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING",
        f"InstrumentationKey=00000000-0000-0000-0000-000000000001;IngestionEndpoint={url}/",
    )


def test_azure_monitor_gets_one_request_and_its_dependencies(client, sink, azure, caplog):
    url, received = sink
    azure(url)
    with client() as c:
        c.post("/ask", json={"question": QUESTION})
    items = [i for path, body in received if "track" in path for i in json.loads(body)]
    items = [i for i in items if i["data"]["baseType"] != "MetricData"]  # the exporter adds one describing the service
    names = sorted((i["data"]["baseType"], i["data"]["baseData"]["name"]) for i in items)
    assert names == [("RemoteDependencyData", "rag.generate"), ("RemoteDependencyData", "rag.retrieve"),
                     ("RemoteDependencyData", "rag.validate"), ("RequestData", "POST /ask")]
    assert len({i["tags"]["ai.operation.id"] for i in items}) == 1
    assert {i["tags"]["ai.cloud.role"] for i in items} == {"azure-runbook-rag"}
    assert [r.getMessage() for r in caplog.records if r.name.startswith("azure") and r.levelno >= logging.ERROR] == []


def test_azure_export_that_fails_leaves_nothing_on_disk(client, azure, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    azure("http://127.0.0.1:9")
    with client() as c:
        assert c.post("/ask", json={"question": QUESTION}).status_code == 200
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_answers_keep_working_when_the_collector_is_down(client, monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    with client() as c:
        assert c.post("/ask", json={"question": QUESTION}).status_code == 200
