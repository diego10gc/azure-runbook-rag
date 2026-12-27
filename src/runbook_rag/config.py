"""Settings from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # optional
    pass


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _secret(name: str) -> str:
    """A secret without surrounding whitespace. Set but blank is an error, so a broken secret can't disable a check."""
    raw = os.getenv(name, "")
    if raw and not raw.strip():
        raise ValueError(f"{name} is set but blank")
    return raw.strip()


@dataclass(frozen=True)
class Settings:
    model: str = field(default_factory=lambda: _env("RAG_MODEL", "claude-opus-5-5"))
    # Opus 5.5 defaults to "medium"; set it explicitly so eval runs are comparable.
    effort: str = field(default_factory=lambda: _env("RAG_EFFORT", "low"))
    judge_model: str = field(default_factory=lambda: _env("RAG_JUDGE_MODEL", "claude-sonnet-5-5"))
    embedder: str = field(default_factory=lambda: _env("RAG_EMBEDDER", "fastembed"))
    index_dir: str = field(default_factory=lambda: _env("RAG_INDEX_DIR", "index"))
    # "off" = search-only: /ask returns 503 instead of calling the LLM (e.g. a deployment without an API key).
    answers: bool = field(default_factory=lambda: _env("RAG_ANSWERS", "on").lower() not in ("off", "false", "0"))
    # /ask protection: callers must send this key in X-API-Key ("" = open), and all callers together
    # get this many answers per minute (0 = no limit).
    ask_api_key: str = field(default_factory=lambda: _secret("RAG_ASK_API_KEY"), repr=False)
    ask_per_minute: int = field(default_factory=lambda: int(_env("RAG_ASK_PER_MINUTE", "0")))
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "5")))
    # Below this best dense similarity we answer "unknown" without calling the LLM.
    # 0 disables the gate (default). Pick a value with `python -m evals.calibrate_gate`.
    min_similarity: float = field(default_factory=lambda: float(_env("RAG_MIN_SIMILARITY", "0")))
    prompt_version: str = field(default_factory=lambda: _env("RAG_PROMPT_VERSION", "v2"))
    # Optional cross-encoder rerank of the top-N hybrid hits ("" = off; "fastembed" = local MiniLM).
    reranker: str = field(default_factory=lambda: _env("RAG_RERANKER", ""))
    rerank_candidates: int = field(default_factory=lambda: int(_env("RAG_RERANK_CANDIDATES", "20")))


def get_settings() -> Settings:
    return Settings()
