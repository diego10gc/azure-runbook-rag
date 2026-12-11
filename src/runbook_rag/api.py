"""FastAPI service.  uvicorn runbook_rag.api:app --reload  ->  http://localhost:8000/docs"""
from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from . import __version__
from .config import get_settings
from .index import HybridIndex
from .llm import ClaudeGenerator
from .models import AskRequest, AskResponse, Retrieved
from .pipeline import RagPipeline


@lru_cache
def get_pipeline() -> RagPipeline:
    s = get_settings()
    return RagPipeline(HybridIndex.load(s.index_dir), ClaudeGenerator(s.model, s.effort), s)


@asynccontextmanager
async def lifespan(app: FastAPI):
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


@app.get("/health")
def health(p: RagPipeline = Depends(get_pipeline)) -> dict:
    return {"status": "ok", "chunks": len(p.index.chunks), "embedder": p.index.embedder.name, "model": p.generator.model}


@app.post("/search", response_model=list[Retrieved])
def search(req: AskRequest, p: RagPipeline = Depends(get_pipeline)) -> list[Retrieved]:
    """Retrieval only (no LLM call). Useful for debugging what the model would see."""
    hits = p.index.search(req.question, k=req.top_k or p.settings.top_k)
    return [Retrieved(chunk_id=h.chunk.id, score=round(h.score, 5), dense=round(h.dense, 4)) for h in hits]


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, p: RagPipeline = Depends(get_pipeline)) -> AskResponse:
    try:
        return p.ask(req.question, top_k=req.top_k)
    except Exception as e:  # surface provider errors as 502, not 500
        if e.__class__.__module__.startswith("anthropic"):
            raise HTTPException(status_code=502, detail=f"LLM provider error: {e.__class__.__name__}") from e
        raise
