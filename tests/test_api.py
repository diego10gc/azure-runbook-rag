from fastapi.testclient import TestClient

from runbook_rag import api
from runbook_rag.config import Settings
from runbook_rag.pipeline import RagPipeline
from tests.fakes import FakeGenerator


def test_ask_endpoint(index):
    pipe = RagPipeline(index, FakeGenerator(), Settings(min_similarity=0))
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
    with TestClient(api.app) as client:
        assert client.get("/health").json()["chunks"] == len(index.chunks)
        r = client.post("/ask", json={"question": "terraform force-unlock state lock"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "answered" and body["citations"][0]["doc_id"] == "terraform-state-lock"
        assert client.post("/ask", json={"question": ""}).status_code == 422
    api.app.dependency_overrides.clear()


def test_ask_returns_503_when_answers_are_off(index):
    """Search-only deployments (no API key) must refuse /ask cleanly and never call the LLM."""
    gen = FakeGenerator()
    pipe = RagPipeline(index, gen, Settings(min_similarity=0, answers=False))
    api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
    try:
        with TestClient(api.app) as client:
            r = client.post("/ask", json={"question": "terraform force-unlock state lock"})
            assert r.status_code == 503 and "/search" in r.json()["detail"]
            assert client.post("/search", json={"question": "terraform state lock"}).status_code == 200
            assert client.get("/health").json()["answers"] is False
    finally:
        api.app.dependency_overrides.clear()


def test_answers_setting_parses_env(monkeypatch):
    monkeypatch.delenv("RAG_ANSWERS", raising=False)
    assert Settings().answers is True
    monkeypatch.setenv("RAG_ANSWERS", "off")
    assert Settings().answers is False
