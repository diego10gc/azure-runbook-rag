"""FastAPI service.  uvicorn runbook_rag.api:app --reload  ->  http://localhost:8000/docs"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager, nullcontext
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import APIKeyHeader

from . import __version__
from .access import RateLimiter, key_matches
from .config import get_settings
from .index import HybridIndex
from .llm import ClaudeGenerator
from .models import AskRequest, AskResponse, Retrieved
from .observability import REQUEST_ID_HEADER, Metrics, Trace, configure_json_logging, new_request_id
from .pipeline import RagPipeline
from .rerank import get_reranker
from .tracing import tracing_from_env

log = logging.getLogger("runbook_rag")
METRICS = Metrics()
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False, description="Needed for /ask if a key is configured.")


@lru_cache
def get_pipeline() -> RagPipeline:
    s = get_settings()
    return RagPipeline(
        HybridIndex.load(s.index_dir), ClaudeGenerator(s.model, s.effort), s, reranker=get_reranker(s.reranker)
    )


@lru_cache
def get_limiter() -> RateLimiter:
    return RateLimiter(get_settings().ask_per_minute)


def require_key(given: str | None = Depends(API_KEY_HEADER), p: RagPipeline = Depends(get_pipeline)) -> None:
    expected = p.settings.ask_api_key
    if expected and not key_matches(given, expected):
        METRICS.inc("rag_ask_rejected_total", reason="auth")
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_json_logging()
    try:
        pipe = app.dependency_overrides.get(get_pipeline, get_pipeline)()  # fail fast on a missing index
    except FileNotFoundError as e:
        raise RuntimeError("Index not found. Run: python -m runbook_rag.ingest corpus/ --out index/") from e
    app.dependency_overrides.get(get_limiter, get_limiter)()  # and on an invalid limit
    if pipe.settings.answers and not pipe.settings.ask_api_key:
        log.warning("ask_unprotected", extra={"fields": {"hint": "set RAG_ASK_API_KEY before exposing /ask"}})
    app.state.tracing = tracing_from_env()
    try:
        yield
    finally:
        if app.state.tracing:
            app.state.tracing.shutdown()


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
        "ask_auth": bool(p.settings.ask_api_key),
    }


@app.post("/search", response_model=list[Retrieved])
def search(req: AskRequest, p: RagPipeline = Depends(get_pipeline)) -> list[Retrieved]:
    """Retrieval only (no LLM call). Useful for debugging what the model would see."""
    hits = p.index.search(req.question, k=req.top_k or p.settings.top_k)
    return [Retrieved(chunk_id=h.chunk.id, score=round(h.score, 5), dense=round(h.dense, 4)) for h in hits]


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(require_key)])
def ask(
    req: AskRequest,
    request: Request,
    p: RagPipeline = Depends(get_pipeline),
    limiter: RateLimiter = Depends(get_limiter),
) -> AskResponse:
    if not p.settings.answers:
        raise HTTPException(status_code=503, detail="Answers are off in this deployment; use POST /search.")
    # Checked here, not in a dependency, so requests that fail validation don't use up the limit.
    wait = limiter.try_acquire()
    if wait is not None:
        METRICS.inc("rag_ask_rejected_total", reason="rate_limit")
        raise HTTPException(status_code=429, detail="Too many questions; retry later.", headers={"Retry-After": str(wait)})
    tracing = getattr(request.app.state, "tracing", None)
    trace = Trace(request.state.request_id, tracing)
    with tracing.request("POST /ask", request.headers) if tracing else nullcontext():
        trace.annotate({"rag.request_id": trace.request_id})
        try:
            res = p.ask(req.question, top_k=req.top_k, trace=trace)
        except Exception as e:  # surface provider errors as 502, not 500
            METRICS.inc("rag_ask_errors_total", error=e.__class__.__name__)
            log.error("ask_failed", extra={"fields": {
                "request_id": trace.request_id, "error": e.__class__.__name__, "stages_ms": trace.stages, **_trace_id(trace)}})
            if e.__class__.__module__.startswith("anthropic"):
                raise HTTPException(status_code=502, detail=f"LLM provider error: {e.__class__.__name__}") from e
            raise
        _record(res, trace)
    return res


def _trace_id(trace: Trace) -> dict[str, str]:
    """Links a log line to its exported trace; empty when nothing is exported."""
    return {"trace_id": trace.tracing.trace_id()} if trace.tracing else {}


def _record(res: AskResponse, trace: Trace) -> None:
    """One structured log line + metrics per answer. The question text is not logged (may hold user data)."""
    METRICS.inc("rag_ask_total", status=res.status, abstained_by=res.abstained_by or "none")
    for stage, ms in trace.stages.items():
        METRICS.observe("rag_stage_seconds", ms / 1000, stage=stage)
    if res.invalid_citations:
        METRICS.inc("rag_invalid_citations_total", len(res.invalid_citations))
    METRICS.inc("rag_llm_tokens_total", res.usage.input_tokens, kind="input")
    METRICS.inc("rag_llm_tokens_total", res.usage.output_tokens, kind="output")
    trace.annotate({
        "rag.status": res.status,
        "rag.abstained_by": res.abstained_by,
        "rag.prompt_version": res.prompt_version,
        "rag.invalid_citations": len(res.invalid_citations),
        "rag.flagged_sources": len(res.flagged_sources),
    })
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
        **_trace_id(trace),
    }})
