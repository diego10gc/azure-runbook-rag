import json
import logging

from fastapi.testclient import TestClient

from runbook_rag import api
from runbook_rag.config import Settings
from runbook_rag.observability import JsonFormatter, Metrics, Trace
from runbook_rag.pipeline import RagPipeline
from tests.fakes import FakeGenerator


def test_trace_records_stage_durations_and_ids():
    t = Trace()
    with t.span("retrieve"):
        pass
    with t.span("generate"):
        pass
    assert list(t.stages) == ["retrieve", "generate"]
    assert all(v >= 0 for v in t.stages.values())
    assert len(t.request_id) == 32 and Trace().request_id != t.request_id
    assert Trace("abc-123").request_id == "abc-123"


def test_trace_records_span_even_when_stage_raises():
    t = Trace()
    try:
        with t.span("generate"):
            raise RuntimeError("provider down")
    except RuntimeError:
        pass
    assert "generate" in t.stages


def test_metrics_prometheus_text_format():
    m = Metrics()
    m.inc("rag_requests_total", endpoint="/ask", status="answered")
    m.inc("rag_requests_total", endpoint="/ask", status="answered")
    m.observe("rag_stage_seconds", 0.03, stage="retrieve")
    m.observe("rag_stage_seconds", 2.0, stage="retrieve")
    text = m.render()
    assert "# TYPE rag_requests_total counter" in text
    assert 'rag_requests_total{endpoint="/ask",status="answered"} 2' in text
    assert "# TYPE rag_stage_seconds histogram" in text
    assert 'rag_stage_seconds_bucket{stage="retrieve",le="0.05"} 1' in text
    assert 'rag_stage_seconds_bucket{stage="retrieve",le="+Inf"} 2' in text
    assert 'rag_stage_seconds_count{stage="retrieve"} 2' in text
    assert 'rag_stage_seconds_sum{stage="retrieve"} 2.03' in text


def test_metrics_escapes_label_values():
    m = Metrics()
    m.inc("x_total", reason='a"b\\c\nd')
    assert 'x_total{reason="a\\"b\\\\c\\nd"} 1' in m.render()


def test_json_formatter_emits_one_json_object_with_extra_fields():
    rec = logging.LogRecord("runbook_rag", logging.INFO, __file__, 1, "ask", None, None)
    rec.fields = {"request_id": "r1", "stages_ms": {"retrieve": 1.5}}
    out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "ask" and out["level"] == "INFO"
    assert out["request_id"] == "r1" and out["stages_ms"] == {"retrieve": 1.5}


def test_pipeline_records_stages_on_trace(index):
    pipe = RagPipeline(index, FakeGenerator(), Settings(min_similarity=0))
    t = Trace()
    pipe.ask("terraform force-unlock state lock", trace=t)
    assert list(t.stages) == ["retrieve", "generate", "validate"]

    gated = Trace()
    RagPipeline(index, FakeGenerator(), Settings(min_similarity=1.1)).ask("anything at all", trace=gated)
    assert list(gated.stages) == ["retrieve"]  # gate abstained: no LLM stage


def test_api_request_id_logs_and_metrics(index, caplog):
    pipe = RagPipeline(index, FakeGenerator(), Settings(min_similarity=0))
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
    api.METRICS.reset()
    try:
        with TestClient(api.app) as client, caplog.at_level(logging.INFO, logger="runbook_rag"):
            r = client.post("/ask", json={"question": "terraform force-unlock state lock"}, headers={"X-Request-ID": "req-42"})
            assert r.status_code == 200 and r.headers["X-Request-ID"] == "req-42"
            generated = client.get("/health").headers["X-Request-ID"]
            assert len(generated) == 32

            rec = next(r for r in caplog.records if r.getMessage() == "ask")
            assert rec.fields["request_id"] == "req-42"
            assert rec.fields["status"] == "answered"
            assert set(rec.fields["stages_ms"]) == {"retrieve", "generate", "validate"}
            assert "question" not in rec.fields  # no raw user text in logs by default

            m = client.get("/metrics")
            assert m.status_code == 200 and m.headers["content-type"].startswith("text/plain")
            assert 'rag_ask_total{status="answered",abstained_by="none"} 1' in m.text
            assert 'rag_stage_seconds_count{stage="generate"} 1' in m.text
            assert "rag_llm_tokens_total{kind=\"input\"} 100" in m.text
    finally:
        api.app.dependency_overrides.clear()


def test_api_rejects_unsafe_request_id(index):
    pipe = RagPipeline(index, FakeGenerator(), Settings(min_similarity=0))
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
    try:
        with TestClient(api.app) as client:
            r = client.get("/health", headers={"X-Request-ID": "bad id;" + "x" * 200})
            assert r.headers["X-Request-ID"] != "bad id;" + "x" * 200
            assert len(r.headers["X-Request-ID"]) == 32
    finally:
        api.app.dependency_overrides.clear()
