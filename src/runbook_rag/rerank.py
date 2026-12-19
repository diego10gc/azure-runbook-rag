"""Second-stage reranking with a local cross-encoder.

Hybrid retrieval (BM25 + dense, RRF) is cheap and has good recall; a cross-encoder reads the
question and each passage *together*, so it judges relevance better but costs one model pass
per candidate. So: take the top `candidates` from hybrid search, rescore them, keep the top k.

- `fastembed` (opt-in): Xenova/ms-marco-MiniLM-L-6-v2 on CPU via ONNX, ~80 MB on first use.
  No API key. Enable with RAG_RERANKER=fastembed (or fastembed:<model>).
- Tests use a fake reranker, so they never download a model.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from .index import Hit, HybridIndex

DEFAULT_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    name: str

    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str = DEFAULT_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model)
        self.name = f"fastembed:{model}"

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts)] if texts else []


def get_reranker(name: str) -> Reranker | None:
    """'' or 'none' -> no reranking (the default)."""
    if name in ("", "none"):
        return None
    if name.startswith("fastembed"):
        return CrossEncoderReranker(name.split(":", 1)[1] if ":" in name else DEFAULT_MODEL)
    raise ValueError(f"unknown reranker {name!r}")


def rerank(hits: list[Hit], query: str, reranker: Reranker, k: int) -> list[Hit]:
    """Reorder hits by cross-encoder score (stable on ties) and keep the top k."""
    if not hits:
        return []
    scores = reranker.score(query, [h.chunk.text for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -scores[i])  # sorted() is stable
    return [replace(hits[i], rerank=float(scores[i])) for i in order[:k]]


def search_reranked(index: HybridIndex, query: str, reranker: Reranker, k: int, candidates: int = 20) -> list[Hit]:
    pool = index.search(query, k=candidates, candidates=candidates)
    return rerank(pool, query, reranker, k)
