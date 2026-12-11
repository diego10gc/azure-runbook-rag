"""Evaluate retrieval, grounding and abstention.

    # retrieval only: no API key, no cost
    python -m evals.run_eval --retrieval-only
    # full run (needs ANTHROPIC_API_KEY or `ant auth login`)
    python -m evals.run_eval
    # compare prompt versions
    python -m evals.run_eval --prompts v1 v2

Writes evals/results/<timestamp>.json and prints a Markdown summary.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from runbook_rag.config import get_settings
from runbook_rag.index import HybridIndex

HERE = Path(__file__).parent
# USD per million tokens (input, output). Update if pricing changes.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fact_present(fact: str, text: str) -> bool:
    """A key fact is a set of alternatives separated by '|'; any match counts."""
    t = text.lower()
    return any(alt.strip().lower() in t for alt in fact.split("|"))


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _div(a: float, b: float) -> float | None:
    return a / b if b else None


# ---------------------------------------------------------------- retrieval
def retrieval_case(index: HybridIndex, row: dict, k: int, mode: str = "hybrid") -> dict:
    hits = index.search(row["question"], k=k, mode=mode)
    docs = [h.chunk.doc_id for h in hits]
    rank = next((i + 1 for i, d in enumerate(docs) if d in row["expected_docs"]), None)
    return {"id": row["id"], "answerable": row["answerable"], "docs": docs, "rank": rank,
            "best_dense": max((h.dense for h in hits), default=0.0)}


def score_retrieval(cases: list[dict], k: int) -> dict:
    ans = [c for c in cases if c["answerable"]]
    out = {
        "n_answerable": len(ans),
        "hit@1": _div(sum(c["rank"] == 1 for c in ans), len(ans)),
        f"hit@{k}": _div(sum(c["rank"] is not None for c in ans), len(ans)),
        "mrr": _div(sum(1 / c["rank"] for c in ans if c["rank"]), len(ans)),
    }
    # How well does the best dense similarity separate answerable from unanswerable questions?
    a = sorted(c["best_dense"] for c in cases if c["answerable"])
    u = sorted(c["best_dense"] for c in cases if not c["answerable"])
    if a and u:
        out["best_dense_answerable_min"] = round(a[0], 4)
        out["best_dense_answerable_median"] = round(statistics.median(a), 4)
        out["best_dense_unanswerable_max"] = round(u[-1], 4)
        out["best_dense_unanswerable_median"] = round(statistics.median(u), 4)
    return out


# --------------------------------------------------------------- generation
def score_generation(cases: list[dict]) -> dict:
    ans = [c for c in cases if c["answerable"]]
    una = [c for c in cases if not c["answerable"]]
    answered = [c for c in ans if c["status"] == "answered"]
    claims = [v for c in cases for v in c.get("verdicts", [])]
    supported = sum(v == "supported" for v in claims)
    lat = sorted(c["latency_ms"] for c in cases)
    in_tok = sum(c["input_tokens"] for c in cases)
    out_tok = sum(c["output_tokens"] for c in cases)
    return {
        "n": len(cases),
        # Task success: answered, and every key fact is in the answer.
        "task_success": _div(sum(c["status"] == "answered" and c["facts_ok"] for c in ans), len(ans)),
        "answer_rate_answerable": _div(len(answered), len(ans)),
        "abstention_recall": _div(sum(c["status"] == "unknown" for c in una), len(una)),
        "abstention_precision": _div(
            sum(c["status"] == "unknown" for c in una), sum(c["status"] == "unknown" for c in cases)
        ),
        "answered_unanswerable": sum(c["status"] == "answered" for c in una),
        "citation_hit": _div(sum(c["cites_expected"] for c in answered), len(answered)),
        "invalid_citation_ids": sum(len(c["invalid_citations"]) for c in cases),
        "claims_judged": len(claims),
        "groundedness": _div(supported, len(claims)),
        "hallucination_rate": _div(len(claims) - supported, len(claims)),
        "answers_with_unsupported_claim": sum(any(v != "supported" for v in c.get("verdicts", [])) for c in cases),
        "latency_p50_ms": lat[len(lat) // 2] if lat else None,
        "latency_p95_ms": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }


def run_generation(pipeline, judge, rows: list[dict], prompt_version: str) -> list[dict]:
    from runbook_rag.models import AskResponse  # noqa: F401  (type only)

    by_id = {c.id: c for c in pipeline.index.chunks}
    cases = []
    for row in rows:
        r = pipeline.ask(row["question"], prompt_version=prompt_version)
        cited_docs = {c.doc_id for c in r.citations}
        case = {
            "id": row["id"], "answerable": row["answerable"], "status": r.status, "answer": r.answer,
            "abstained_by": r.abstained_by, "cited": [c.chunk_id for c in r.citations],
            "cites_expected": bool(cited_docs & set(row["expected_docs"])),
            "facts_ok": all(fact_present(f, r.answer) for f in row["key_facts"]),
            "invalid_citations": r.invalid_citations, "latency_ms": r.latency_ms,
            "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens,
        }
        if judge and r.status == "answered" and r.claims:
            verdicts, usage = judge.judge(
                [{"text": c.text, "sources": [by_id[s].text for s in c.sources]} for c in r.claims]
            )
            case["verdicts"] = [v.verdict for v in verdicts]
            case["judge_reasons"] = [v.reason for v in verdicts if v.verdict != "supported"]
            case["judge_input_tokens"], case["judge_output_tokens"] = usage["input_tokens"], usage["output_tokens"]
        cases.append(case)
        print(f"  {row['id']}: {r.status:8s} facts={'ok' if case['facts_ok'] else '--'} "
              f"cites_expected={case['cites_expected']} {r.latency_ms}ms", flush=True)
    return cases


def cost(model: str, in_tok: int, out_tok: int) -> float | None:
    p = PRICES.get(model)
    return None if not p else round(in_tok / 1e6 * p[0] + out_tok / 1e6 * p[1], 4)


def markdown(summary: dict) -> str:
    r = summary["retrieval"]
    k = summary["top_k"]
    lines = [
        f"### Retrieval ({summary['embedder']}, top-{k}, {r['n_answerable']} answerable questions)",
        "", f"| hit@1 | hit@{k} | MRR | retriever |", "|---|---|---|---|",
    ]
    for name, rr in [("hybrid (BM25 + dense, RRF)", r)] + list(summary.get("retrieval_ablation", {}).items()):
        lines.append(f"| {pct(rr['hit@1'])} | {pct(rr[f'hit@{k}'])} | {rr['mrr']:.3f} | {name} |")
    if "best_dense_unanswerable_max" in r:
        lines += ["", f"Best dense similarity: answerable min {r['best_dense_answerable_min']}, "
                  f"median {r['best_dense_answerable_median']}; unanswerable median "
                  f"{r['best_dense_unanswerable_median']}, max {r['best_dense_unanswerable_max']} "
                  "(use this to choose RAG_MIN_SIMILARITY)."]
    for pv, g in summary.get("generation", {}).items():
        lines += [
            "", f"### Generation: prompt {pv}, {summary['model']} (judge: {summary['judge_model']})", "",
            "| metric | value |", "|---|---|",
            f"| task success (answered + all key facts) | {pct(g['task_success'])} |",
            f"| citation hit (cites an expected runbook) | {pct(g['citation_hit'])} |",
            f"| groundedness (claims supported by cited source) | {pct(g['groundedness'])} ({g['claims_judged']} claims) |",
            f"| hallucination rate (unsupported claims) | {pct(g['hallucination_rate'])} |",
            f"| abstention recall (unanswerable -> \"unknown\") | {pct(g['abstention_recall'])} |",
            f"| abstention precision | {pct(g['abstention_precision'])} |",
            f"| false abstention (answerable -> \"unknown\") | {pct(None if g['answer_rate_answerable'] is None else 1 - g['answer_rate_answerable'])} |",
            f"| invalid citation ids | {g['invalid_citation_ids']} |",
            f"| latency p50 / p95 | {g['latency_p50_ms']} ms / {g['latency_p95_ms']} ms |",
            f"| cost (answers only) | ${g['cost_usd']} for {g['n']} questions |",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default=str(HERE / "dataset.jsonl"))
    p.add_argument("--index", default=s.index_dir)
    p.add_argument("--top-k", type=int, default=s.top_k)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--prompts", nargs="+", default=[s.prompt_version])
    p.add_argument("--limit", type=int)
    a = p.parse_args(argv)

    rows = load_dataset(Path(a.dataset))[: a.limit]
    index = HybridIndex.load(a.index)
    rcases = [retrieval_case(index, r, a.top_k) for r in rows]
    summary: dict = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset": a.dataset, "n": len(rows),
        "embedder": index.embedder.name, "top_k": a.top_k, "model": s.model, "judge_model": s.judge_model,
        "retrieval": score_retrieval(rcases, a.top_k), "retrieval_cases": rcases,
        # Ablation: same questions, one retriever at a time.
        "retrieval_ablation": {
            m: score_retrieval([retrieval_case(index, r, a.top_k, m) for r in rows], a.top_k) for m in ("bm25", "dense")
        },
    }

    if not a.retrieval_only:
        from evals.judge import ClaudeJudge
        from runbook_rag.llm import ClaudeGenerator
        from runbook_rag.pipeline import RagPipeline

        pipeline = RagPipeline(index, ClaudeGenerator(s.model, s.effort), s)
        judge = None if a.no_judge else ClaudeJudge(s.judge_model)
        summary["generation"], summary["generation_cases"] = {}, {}
        for pv in a.prompts:
            print(f"prompt {pv}:")
            cases = run_generation(pipeline, judge, rows, pv)
            g = score_generation(cases)
            g["cost_usd"] = cost(s.model, g["input_tokens"], g["output_tokens"])
            g["judge_cost_usd"] = cost(
                s.judge_model, sum(c.get("judge_input_tokens", 0) for c in cases),
                sum(c.get("judge_output_tokens", 0) for c in cases),
            )
            summary["generation"][pv] = g
            summary["generation_cases"][pv] = cases

    out = HERE / "results" / f"{summary['timestamp'].replace(':', '')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print()
    print(markdown(summary))
    print(f"\nfull results: {out}")
    return summary


if __name__ == "__main__":
    main()
