"""retrieve -> (rerank) -> gate -> (flag injections) -> generate -> validate citations."""
from __future__ import annotations

import time

from .config import Settings
from .guard import scan
from .index import HybridIndex
from .llm import Generator
from .models import AskResponse, Citation, Claim, Retrieved, Usage
from .observability import Trace
from .rerank import Reranker, rerank

NO_CONTEXT = "I don't know: the runbooks I have don't cover this question."


class RagPipeline:
    def __init__(
        self, index: HybridIndex, generator: Generator, settings: Settings, reranker: Reranker | None = None
    ):
        self.index = index
        self.reranker = reranker
        self.generator = generator
        self.settings = settings

    def ask(
        self, question: str, top_k: int | None = None, prompt_version: str | None = None, trace: Trace | None = None
    ) -> AskResponse:
        t0 = time.perf_counter()
        trace = trace or Trace()
        pv = prompt_version or self.settings.prompt_version
        k = top_k or self.settings.top_k
        with trace.span("retrieve"):
            hits = self.index.search(question, k=self.settings.rerank_candidates if self.reranker else k)
        if self.reranker:
            with trace.span("rerank"):
                hits = rerank(hits, question, self.reranker, k)
        retrieved = [
            Retrieved(
                chunk_id=h.chunk.id, score=round(h.score, 5), dense=round(h.dense, 4),
                rerank=None if h.rerank is None else round(h.rerank, 4),
            )
            for h in hits
        ]
        flagged = [h.chunk.id for h in hits if scan(h.chunk.text)]
        base = dict(
            question=question, retrieved=retrieved, flagged_sources=flagged, prompt_version=pv, model=self.generator.model
        )

        # Gate: nothing relevant retrieved -> abstain without paying for an LLM call.
        best = max((h.dense for h in hits), default=0.0)
        if not hits or best < self.settings.min_similarity:
            return AskResponse(
                status="unknown", answer=NO_CONTEXT, abstained_by="gate",
                latency_ms=int((time.perf_counter() - t0) * 1000), **base,
            )

        with trace.span("generate"):
            gen = self.generator.generate(question, hits, pv)
            trace.annotate({
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": self.generator.model,
                "gen_ai.usage.input_tokens": gen.input_tokens,
                "gen_ai.usage.output_tokens": gen.output_tokens,
            })
        by_id = {h.chunk.id: h.chunk for h in hits}

        # Never trust citations blindly: drop ids that were not in the context.
        with trace.span("validate"):
            invalid: list[str] = []
            claims: list[Claim] = []
            for c in gen.answer.claims:
                ok = [s for s in c.sources if s in by_id]
                invalid += [s for s in c.sources if s not in by_id]
                claims.append(Claim(text=c.text, sources=ok))
            cited = list(dict.fromkeys(s for c in claims for s in c.sources))
            citations = [
                Citation(chunk_id=i, doc_id=by_id[i].doc_id, title=by_id[i].title, section=by_id[i].section)
                for i in cited
            ]

        status = gen.answer.status
        abstained = "refusal" if gen.refused else ("model" if status == "unknown" else None)
        return AskResponse(
            status=status,
            answer=gen.answer.answer,
            claims=claims if status == "answered" else [],
            citations=citations if status == "answered" else [],
            abstained_by=abstained,
            invalid_citations=invalid,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            usage=Usage(input_tokens=gen.input_tokens, output_tokens=gen.output_tokens),
            **base,
        )
