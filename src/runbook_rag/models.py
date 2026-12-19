"""Schemas: what the model must return, and what the API returns."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str = Field(description="One factual statement from the answer.")
    sources: list[str] = Field(description="Ids of the sources that state this claim, e.g. 'job-timeout#1'.")


class RagAnswer(BaseModel):
    """Structured output the LLM must produce."""

    status: Literal["answered", "unknown"]
    answer: str
    claims: list[Claim]


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str


class Retrieved(BaseModel):
    chunk_id: str
    score: float
    dense: float
    rerank: float | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class AskResponse(BaseModel):
    question: str
    status: Literal["answered", "unknown"]
    answer: str
    claims: list[Claim] = []
    citations: list[Citation] = []
    retrieved: list[Retrieved] = []
    abstained_by: Literal["gate", "model", "refusal"] | None = None
    invalid_citations: list[str] = []
    # Retrieved chunks that matched a prompt-injection pattern (their suspect lines were stripped).
    flagged_sources: list[str] = []
    prompt_version: str
    model: str
    latency_ms: int
    usage: Usage = Usage()
