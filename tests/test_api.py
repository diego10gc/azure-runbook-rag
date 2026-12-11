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
