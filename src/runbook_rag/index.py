"""Hybrid retrieval: BM25 (exact error codes, CLI flags) + dense vectors (paraphrases),
fused with Reciprocal Rank Fusion (RRF)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_document, load_corpus
from .embeddings import Embedder, get_embedder

WORD = re.compile(r"[a-z0-9_]+(?:[.\-][a-z0-9_]+)*")
STOP = set("a an and are as at be by can do does for from how i if in is it my of on or our the this to we what when where which why with you your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in WORD.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused RRF score
    dense: float  # cosine similarity
    bm25_rank: int | None
    dense_rank: int
    rerank: float | None = None  # cross-encoder score, set only when a reranker ran


class HybridIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    # ---- build / persist -------------------------------------------------
    @classmethod
    def build(cls, corpus_dir: str | Path, embedder: Embedder) -> HybridIndex:
        chunks = [c for d in load_corpus(corpus_dir) for c in chunk_document(d)]
        return cls(chunks, embedder.embed([c.text for c in chunks]), embedder)

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(json.dumps([c.model_dump() for c in self.chunks], indent=1))
        np.save(out / "vectors.npy", self.vectors)
        (out / "meta.json").write_text(json.dumps({"embedder": self.embedder.name, "n_chunks": len(self.chunks)}))

    @classmethod
    def load(cls, in_dir: str | Path, embedder: Embedder | None = None) -> HybridIndex:
        d = Path(in_dir)
        meta = json.loads((d / "meta.json").read_text())
        embedder = embedder or get_embedder(meta["embedder"])
        if embedder.name != meta["embedder"]:
            raise ValueError(f"index built with {meta['embedder']}, query embedder is {embedder.name}")
        chunks = [Chunk(**c) for c in json.loads((d / "chunks.json").read_text())]
        return cls(chunks, np.load(d / "vectors.npy"), embedder)

    # ---- query -----------------------------------------------------------
    def search(
        self, query: str, k: int = 5, rrf_k: int = 60, candidates: int = 20, mode: str = "hybrid"
    ) -> list[Hit]:
        """mode: 'hybrid' (default), 'bm25' or 'dense' (the last two exist for ablation in the eval)."""
        if not self.chunks:
            return []
        qv = self.embedder.embed_query(query)
        dense = self.vectors @ qv
        dense_order = np.argsort(-dense)[:candidates]
        bm = self.bm25.get_scores(tokenize(query))
        bm_order = [i for i in np.argsort(-bm)[:candidates] if bm[i] > 0]

        if mode == "bm25":
            dense_order = np.array([], dtype=int)
        elif mode == "dense":
            bm_order = []
        fused: dict[int, float] = {}
        for rank, i in enumerate(dense_order):
            fused[int(i)] = fused.get(int(i), 0) + 1 / (rrf_k + rank + 1)
        for rank, i in enumerate(bm_order):
            fused[int(i)] = fused.get(int(i), 0) + 1 / (rrf_k + rank + 1)
        bm_rank = {int(i): r for r, i in enumerate(bm_order)}
        dn_rank = {int(i): r for r, i in enumerate(dense_order)}
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            Hit(self.chunks[i], fused[i], float(dense[i]), bm_rank.get(i), dn_rank.get(i, candidates))
            for i in top
        ]
