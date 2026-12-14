# azure-runbook-rag

[![ci](https://github.com/diego10gc/azure-runbook-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/diego10gc/azure-runbook-rag/actions/workflows/ci.yml)

A small, production-shaped **RAG (Retrieval-Augmented Generation)** service that answers
on-call questions about Azure DevOps pipelines and Azure operations from a set of runbooks.
Every answer cites the runbook sections it used, and the service says **"I don't know"**
instead of guessing when the runbooks don't cover the question.

The point of the project is less the chatbot and more the **evaluation**: retrieval hit rate,
claim-level groundedness (hallucination rate), citation accuracy, abstention on unanswerable
questions, task success, latency and cost, so that every change to chunking, retrieval or
prompts is a measured change.

```mermaid
flowchart LR
    MD[corpus/*.md<br/>runbooks] --> CH[Heading-aware<br/>chunking]
    CH --> BM[BM25 index]
    CH --> EM[Embeddings<br/>bge-small, local]
    Q[POST /ask] --> R{Hybrid retrieval<br/>RRF fusion}
    BM --> R
    EM --> R
    R --> G{Similarity gate}
    G -- weak evidence --> U["status: unknown<br/>(no LLM call)"]
    G -- evidence --> LLM[Claude<br/>structured output<br/>claims + source ids]
    LLM --> V[Citation validation<br/>drop ids not in context]
    V --> A[Answer + citations<br/>or unknown]
    DS[(evals/dataset.jsonl<br/>34 answerable + 10 unanswerable)] --> EV[evals/run_eval.py]
    A --> EV
    EV --> J[LLM judge<br/>claim vs cited source]
    EV --> M[hit@k, MRR, groundedness,<br/>abstention, task success,<br/>latency, cost]
```

## How it works

| Step | What | Why |
|---|---|---|
| Chunking | Split each runbook on `##` sections (Symptoms / Cause / Fix / Verify); every chunk carries the runbook title | A "Fix" chunk on its own doesn't say what it fixes |
| Retrieval | BM25 + dense vectors (`BAAI/bge-small-en-v1.5`, runs locally via fastembed), fused with Reciprocal Rank Fusion | BM25 catches exact error codes (`AADSTS7000222`, `NU1301`); vectors catch paraphrases |
| Gate | Optional: if the best similarity is below `RAG_MIN_SIMILARITY`, return `unknown` without calling the LLM | Saves cost and avoids answering from irrelevant context |
| Generation | Claude with **structured output** (`status`, `answer`, `claims[]` each with `sources[]`), versioned prompts | Claim-level citations make grounding checkable |
| Validation | Source ids the model cites that were not in the context are dropped and reported | Never trust citations blindly |
| Observability | Request id per call, per-stage timings (`retrieve`, `generate`, `validate`), one JSON log line per answer, Prometheus metrics at `/metrics` | Answers "why was this slow / why did it abstain / what did it cost" without reading code |

## Evaluation

`evals/dataset.jsonl` has 44 questions: 34 answerable (each labelled with the runbook that
answers it and the key facts a correct answer must contain) and 10 unanswerable, including
near misses such as "How much does a Microsoft-hosted parallel job cost?" where the corpus
talks about parallel jobs but not prices.

| Metric | How it is measured |
|---|---|
| hit@1, hit@k, MRR | Rank of the first chunk from the expected runbook |
| Retriever ablation | Same questions with BM25 only and dense only |
| Task success | Answered, and every key fact is in the answer |
| Citation hit | Answer cites the expected runbook |
| Groundedness / hallucination rate | LLM judge checks each claim against the text of the sources it cites; unsupported claims count as hallucinations |
| Abstention recall / precision | Unanswerable questions answered "unknown", and how many "unknown"s were right |
| False abstention | Answerable questions answered "unknown" |
| Latency p50/p95, tokens, cost | From API usage |

```bash
python -m evals.run_eval --retrieval-only        # free, no API key
python -m evals.run_eval                         # full run with the judge
python -m evals.run_eval --prompts v1 v2         # compare prompt versions
```

### Results

Retrieval on the 34 answerable questions, top-5, from the first CI run on 2026-12-11
([run](https://github.com/diego10gc/azure-runbook-rag/actions/runs/48792455380)):

| Embedder | hit@1 | hit@5 | MRR | retriever |
|---|---|---|---|---|
| bge-small-en-v1.5 | **97.1%** | **100.0%** | **0.985** | hybrid (BM25 + dense, RRF) |
| bge-small-en-v1.5 | 97.1% | 100.0% | 0.976 | dense only |
| - | 94.1% | 100.0% | 0.971 | BM25 only |
| hashing (offline test embedder) | 91.2% | 100.0% | 0.944 | hybrid |
| hashing (offline test embedder) | 79.4% | 94.1% | 0.841 | dense only |

With a real embedding model, hybrid retrieval beats either retriever alone. With the weak
hashing embedder, fusion is slightly *worse* than BM25 alone, which is exactly what the
ablation is there to catch. On a 21-document corpus these numbers are near the ceiling; the
retrieval questions get interesting once the corpus grows.

Generation metrics (task success, groundedness, hallucination rate, abstention) are
**pending the first full run with an API key** and will be added here; they are not estimated.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ant auth login                      # or: export ANTHROPIC_API_KEY=...
python -m runbook_rag.ingest corpus --out index
uvicorn runbook_rag.api:app --reload
# open http://localhost:8000/docs
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Terraform says error acquiring the state lock. What do I do?"}' | jq
```

Or with Docker:

```bash
docker build -t azure-runbook-rag .
docker run -e ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY -p 8000:8000 azure-runbook-rag
```

### API

| Endpoint | |
|---|---|
| `POST /ask` | `{"question": "...", "top_k": 5}` returns `status` (`answered` / `unknown`), `answer`, `claims` with source ids, `citations`, `retrieved` chunks with scores, `abstained_by` (`gate` / `model`), `invalid_citations`, `latency_ms`, token `usage` |
| `POST /search` | Retrieval only, no LLM call |
| `GET /health` | Index size, embedder, model |
| `GET /metrics` | Prometheus text format: `rag_ask_total{status,abstained_by}`, `rag_stage_seconds` histogram per stage, `rag_llm_tokens_total{kind}`, `rag_invalid_citations_total`, `rag_ask_errors_total{error}`, `rag_http_requests_total{method,path,code}`, `rag_http_request_seconds` |

Every response carries an `X-Request-ID` header. Send your own (letters, digits, `.`, `_`, `-`, up to 64 chars)
to correlate with upstream logs; anything else is replaced by a generated id. Each `/ask` writes one JSON log
line with the request id, status, abstention reason, top chunk ids, cited ids, token counts and `stages_ms`.
The question text is deliberately not logged, since it can contain user data.

```json
{"level": "INFO", "msg": "ask", "request_id": "d886cb0c...", "status": "answered", "abstained_by": null,
 "top_chunks": ["no-hosted-parallelism#0", "..."], "cited": ["no-hosted-parallelism#0"], "invalid_citations": 0,
 "input_tokens": 100, "output_tokens": 20, "stages_ms": {"retrieve": 0.616, "generate": 0.02, "validate": 0.012}}
```
(Sample from a local run with the fake generator; real `generate` times are dominated by the LLM call.)

## Layout

| Path | What |
|---|---|
| `corpus/` | 21 sample runbooks (see [corpus/README.md](corpus/README.md)) |
| `src/runbook_rag/chunking.py` | Front matter parsing and heading-aware chunking |
| `src/runbook_rag/embeddings.py` | `fastembed` (bge-small) and offline `hashing` embedders |
| `src/runbook_rag/index.py` | Hybrid BM25 + dense index with RRF, save/load |
| `src/runbook_rag/prompts.py` | Versioned system prompts (`v1` baseline, `v2` strict grounding) |
| `src/runbook_rag/llm.py` | Claude structured-output generator behind a `Generator` protocol |
| `src/runbook_rag/pipeline.py` | retrieve, gate, generate, validate citations |
| `src/runbook_rag/observability.py` | Request ids, stage timing, JSON log formatter, Prometheus-format metrics (no extra dependencies) |
| `src/runbook_rag/api.py` | FastAPI app (OpenAPI docs at `/docs`) |
| `evals/` | Dataset, LLM judge, eval runner |
| `tests/` | Unit and API tests with a fake LLM (no network, no cost) |
| `.github/workflows/ci.yml` | Lint + tests, free retrieval eval on every push, full eval on demand |

## Configuration

See [.env.example](.env.example). Defaults: `claude-opus-5-5` at `low` effort for answers,
`claude-sonnet-5-5` as the judge, top-5 retrieval, prompt `v2`, gate off.

## Limitations

- The corpus is small and written for the demo; real runbooks are messier (tables, screenshots, stale steps).
- Key-fact matching is a substring check, so it can miss correct paraphrases.
- The judge is itself an LLM; spot-check its "unsupported" verdicts (the results JSON stores its reasons).
- No reranker yet; with a larger corpus, a cross-encoder reranker on the top 20 is the next step.
- Metrics are kept in process memory: with several uvicorn workers each reports its own counters, and they reset
  on restart. Stage timings are not exported as OpenTelemetry spans yet; the stage names are chosen to map 1:1
  when an exporter (e.g. Azure Monitor) is added.

## License

MIT. Runbook content in `corpus/` is sample material, not official Microsoft documentation.
