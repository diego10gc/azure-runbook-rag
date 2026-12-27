import pytest

from evals.run_eval import main as run_eval_main
from runbook_rag.config import Settings
from runbook_rag.observability import Trace
from runbook_rag.pipeline import RagPipeline
from runbook_rag.rerank import get_reranker, rerank, search_reranked
from tests.fakes import FakeGenerator


class KeywordReranker:
    """Fake cross-encoder: scores a passage by whether it contains a target word. No model download."""

    name = "fake-keyword"

    def __init__(self, word: str):
        self.word = word
        self.calls: list[tuple[str, int]] = []

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, len(texts)))
        return [1.0 if self.word in t.lower() else 0.0 for t in texts]


def test_rerank_reorders_by_score_and_keeps_k(index):
    hits = index.search("pipeline failed", k=10, candidates=10)
    out = rerank(hits, "pipeline failed", KeywordReranker("agent"), k=10)
    scores = [h.rerank for h in out]
    assert scores == sorted(scores, reverse=True) and 1.0 in scores and 0.0 in scores
    # within equal scores the hybrid order is kept (stable sort)
    pos = {h.chunk.id: i for i, h in enumerate(hits)}
    ones = [pos[h.chunk.id] for h in out if h.rerank == 1.0]
    assert ones == sorted(ones)
    assert len(rerank(hits, "q", KeywordReranker("agent"), k=3)) == 3
    # fused and dense scores are kept for auditing
    assert {(h.chunk.id, h.dense) for h in out} == {(h.chunk.id, h.dense) for h in hits}


def test_rerank_is_stable_on_ties(index):
    hits = index.search("Docker Hub rate limit", k=5)
    out = rerank(hits, "q", KeywordReranker("zzz-never"), k=5)
    assert [h.chunk.id for h in out] == [h.chunk.id for h in hits]


def test_rerank_empty():
    assert rerank([], "q", KeywordReranker("x"), k=5) == []


def test_search_reranked_scores_the_candidate_pool(index):
    rr = KeywordReranker("terraform")
    out = search_reranked(index, "deployment is stuck waiting on a lock", rr, k=5, candidates=20)
    assert len(out) == 5
    assert rr.calls and rr.calls[0][1] >= 5  # scored more candidates than it returns
    assert out[0].chunk.doc_id == "terraform-state-lock"


def test_get_reranker_off_by_default_and_rejects_unknown():
    assert get_reranker("") is None
    assert get_reranker("none") is None
    with pytest.raises(ValueError):
        get_reranker("bogus")


def test_pipeline_uses_reranker_and_times_the_stage(index):
    rr = KeywordReranker("terraform")
    p = RagPipeline(index, FakeGenerator(), Settings(min_similarity=0), reranker=rr)
    trace = Trace()
    r = p.ask("deployment is stuck waiting on a lock", trace=trace)
    assert rr.calls
    assert "rerank" in trace.stages
    assert r.retrieved[0].chunk_id.startswith("terraform-state-lock")
    assert r.retrieved[0].rerank == 1.0


def test_pipeline_without_reranker_is_unchanged(index):
    trace = Trace()
    r = RagPipeline(index, FakeGenerator(), Settings(min_similarity=0)).ask("Docker Hub rate limit", trace=trace)
    assert "rerank" not in trace.stages
    assert r.retrieved[0].rerank is None


def test_eval_reports_rerank_ablation_and_latency(index, tmp_path, monkeypatch):
    index.save(tmp_path / "idx")
    monkeypatch.setattr("evals.run_eval.get_reranker", lambda name: KeywordReranker("docker"))
    s = run_eval_main(["--retrieval-only", "--index", str(tmp_path / "idx"), "--rerank", "fake", "--limit", "4"])
    row = s["retrieval_ablation"]["hybrid + rerank (fake-keyword)"]
    assert row["n_answerable"] >= 1 and "mrr" in row
    assert s["rerank_latency_ms"]["p50"] >= 0
    assert s["rerank_paired"]["n"] == row["n_answerable"]
    assert {c["id"] for c in s["rerank_cases"]} == {c["id"] for c in s["retrieval_cases"]}
