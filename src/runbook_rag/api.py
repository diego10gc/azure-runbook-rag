"""FastAPI service.  uvicorn runbook_rag.api:app --reload  ->  http://localhost:8000/docs"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request, Response

from . import __version__
from .config import get_settings
from .index import HybridIndex
from .llm import ClaudeGenerator
from .models import AskRequest, AskResponse, Retrieved
from .observability import REQUEST_ID_HEADER, Metrics, Trace, configure_json_logging, new_request_id
from .pipeline import RagPipeline
from .rerank import get_reranker

log = logging.getLogger("runbook_rag")
METRICS = Metrics()


@lru_cache
def get_pipeline() -> RagPipeline:
    s = get_settings()
    return RagPipeline(
        HybridIndex.load(s.index_dir), ClaudeGenerator(s.model, s.effort), s, reranker=get_reranker(s.reranker)
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_json_logging()
    try:
        app.dependency_overrides.get(get_pipeline, get_pipeline)()  # fail fast on a missing index
    except FileNotFoundError as e:
        raise RuntimeError("Index not found. Run: python -m runbook_rag.ingest corpus/ --out index/") from e
    yield


app = FastAPI(
    title="Azure Runbook RAG",
    version=__version__,
    description="Grounded Q&A over Azure DevOps / Azure runbooks, with citations and abstention.",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Give every request an id (or keep the caller's), time it, and count it."""
    request.state.request_id = new_request_id(request.headers.get(REQUEST_ID_HEADER))
    t0 = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    path = getattr(route, "path", "unmatched")  # route template, so ids in URLs can't explode label cardinality
    METRICS.inc("rag_http_requests_total", method=request.method, path=path, code=str(response.status_code))
    METRICS.observe("rag_http_request_seconds", time.perf_counter() - t0, path=path)
    response.headers[REQUEST_ID_HEADER] = request.state.request_id
    return response


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus text format (scrape with Prometheus or Azure Monitor managed Prometheus)."""
    return Response(METRICS.render(), media_type="text/plain; version=0.0.4")


@app.get("/health")
def health(p: RagPipeline = Depends(get_pipeline)) -> dict:
    return {
        "status": "ok",
        "chunks": len(p.index.chunks),
        "embedder": p.index.embedder.name,
        "model": p.generator.model,
        "answers": p.settings.answers,
    }


@app.post("/search", response_model=list[Retrieved])
def search(req: AskRequest, p: RagPipeline = Depends(get_pipeline)) -> list[Retrieved]:
    """Retrieval only (no LLM call). Useful for debugging what the model would see."""
    hits = p.index.search(req.question, k=req.top_k or p.settings.top_k)
    return [Retrieved(chunk_id=h.chunk.id, score=round(h.score, 5), dense=round(h.dense, 4)) for h in hits]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, request: Request, p: RagPipeline = Depends(get_pipeline)) -> AskResponse:
    if not p.settings.answers:
        raise HTTPException(status_code=503, detail="Answers are off in this deployment; use POST /search.")
    trace = Trace(request.state.request_id)
    try:
        res = p.ask(req.question, top_k=req.top_k, trace=trace)
    except Exception as e:  # surface provider errors as 502, not 500
        METRICS.inc("rag_ask_errors_total", error=e.__class__.__name__)
        log.error("ask_failed", extra={"fields": {
            "request_id": trace.request_id, "error": e.__class__.__name__, "stages_ms": trace.stages}})
        if e.__class__.__module__.startswith("anthropic"):
            raise HTTPException(status_code=502, detail=f"LLM provider error: {e.__class__.__name__}") from e
        raise
    _record(res, trace)
    return res


def _record(res: AskResponse, trace: Trace) -> None:
    """One structured log line + metrics per answer. The question text is not logged (may hold user data)."""
    METRICS.inc("rag_ask_total", status=res.status, abstained_by=res.abstained_by or "none")
    for stage, ms in trace.stages.items():
        METRICS.observe("rag_stage_seconds", ms / 1000, stage=stage)
    if res.invalid_citations:
        METRICS.inc("rag_invalid_citations_total", len(res.invalid_citations))
    METRICS.inc("rag_llm_tokens_total", res.usage.input_tokens, kind="input")
    METRICS.inc("rag_llm_tokens_total", res.usage.output_tokens, kind="output")
    log.info("ask", extra={"fields": {
        "request_id": trace.request_id,
        "status": res.status,
        "abstained_by": res.abstained_by,
        "prompt_version": res.prompt_version,
        "model": res.model,
        "top_chunks": [r.chunk_id for r in res.retrieved[:3]],
        "cited": [c.chunk_id for c in res.citations],
        "invalid_citations": len(res.invalid_citations),
        "input_tokens": res.usage.input_tokens,
        "output_tokens": res.usage.output_tokens,
        "latency_ms": res.latency_ms,
        "stages_ms": trace.stages,
    }})
