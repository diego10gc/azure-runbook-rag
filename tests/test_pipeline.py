from runbook_rag.config import Settings
from runbook_rag.pipeline import RagPipeline
from tests.fakes import FakeGenerator


def test_answer_with_valid_citations(index):
    p = RagPipeline(index, FakeGenerator(bad_citation=True), Settings(min_similarity=0))
    r = p.ask("Docker Hub toomanyrequests pull rate limit")
    assert r.status == "answered"
    assert r.invalid_citations == ["made-up#9"]  # hallucinated id is dropped and reported
    assert all(c.chunk_id != "made-up#9" for c in r.citations)
    assert r.citations[0].doc_id == "docker-hub-rate-limit"


def test_gate_abstains_without_llm_call(index):
    gen = FakeGenerator()
    p = RagPipeline(index, gen, Settings(min_similarity=0.99))
    r = p.ask("What is the airspeed of an unladen swallow?")
    assert r.status == "unknown" and r.abstained_by == "gate" and gen.calls == 0


def test_model_abstention(index):
    p = RagPipeline(index, FakeGenerator(status="unknown"), Settings(min_similarity=0))
    r = p.ask("How do I set up Boards swimlanes?")
    assert r.status == "unknown" and r.abstained_by == "model" and r.citations == []
