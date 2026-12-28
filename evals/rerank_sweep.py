"""How many candidates should the reranker rescore, and is the bigger cross-encoder worth it?

    python -m evals.rerank_sweep                       # local models, no API key
    python -m evals.rerank_sweep --candidates 10 20 40 --rerankers fastembed

Every reranker x candidate count is scored on dev questions only: the hard set's *dev* split plus the
dev-only questions in dataset_dev_extra.jsonl (`--extra-dev ""` leaves those out). One setting is picked there
with a rule fixed in advance (`choose`): best MRR, and on a tie the cheaper one. Only that setting is then
scored on the held-out test split, paired with plain hybrid retrieval. Trying many settings on the test
split and reporting the best would overstate the result.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from evals.run_eval import (
    HERE,
    filter_split,
    load_dataset,
    markdown_paired,
    paired_compare,
    pct,
    retrieval_case,
    score_retrieval,
)
from runbook_rag.config import get_settings
from runbook_rag.index import HybridIndex
from runbook_rag.rerank import get_reranker

RERANKERS = ("fastembed", "fastembed:Xenova/ms-marco-MiniLM-L-12-v2")


def choose(settings: list[dict]) -> dict:
    """Best dev MRR; a tie goes to the lower median latency. Latency is the only cost that differs."""
    return min(settings, key=lambda s: (-round(s["mrr"], 6), s["latency_p50_ms"]))


def sweep(index: HybridIndex, rows: list[dict], rerankers: list, counts: list[int], k: int) -> tuple[list[dict], list[dict]]:
    """(hybrid cases, one result per reranker x candidate count), all on the same rows."""
    base = [retrieval_case(index, r, k) for r in rows]
    settings = []
    for rr in rerankers:
        rr.score("warm up", ["first call loads the model"])
        for n in counts:
            cases = [retrieval_case(index, r, k, reranker=rr, candidates=n) for r in rows]
            pair = paired_compare(base, cases, k)
            settings.append({
                "reranker": rr.name, "candidates": n, **score_retrieval(cases, k),
                "latency_p50_ms": round(statistics.median(c["latency_ms"] for c in cases), 1),
                "mrr_diff": pair["mrr_diff"], "mrr_diff_ci95": pair["mrr_diff_ci95"],
            })
    return base, settings


def markdown(result: dict) -> str:
    k, base, best = result["top_k"], result["dev_hybrid"], result["chosen"]
    lines = [
        f"### Rerank sweep ({result['embedder']}, top-{k}, dev questions, {base['n_answerable']} answerable questions)", "",
        f"| reranker | candidates | hit@1 | hit@{k} | all@{k} | MRR | MRR vs hybrid [95% CI] | p50 per question |",
        "|---|---|---|---|---|---|---|---|",
        f"| none (hybrid) | - | {pct(base['hit@1'])} | {pct(base[f'hit@{k}'])} | {pct(base[f'all@{k}'])} "
        f"| {base['mrr']:.3f} | - | - |",
    ]
    for s in result["settings"]:
        lo, hi = s["mrr_diff_ci95"]
        lines.append(f"| {s['reranker']} | {s['candidates']} | {pct(s['hit@1'])} | {pct(s[f'hit@{k}'])} | {pct(s[f'all@{k}'])} "
                     f"| {s['mrr']:.3f} | {s['mrr_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {s['latency_p50_ms']:.0f} ms |")
    t = result["test_chosen"]
    lines += ["", f"Picked on dev: {best['reranker']}, {best['candidates']} candidates. Held-out test split "
              f"({t['n_answerable']} questions): hit@1 {pct(t['hit@1'])}, hit@{k} {pct(t[f'hit@{k}'])}, "
              f"all@{k} {pct(t[f'all@{k}'])}, MRR {t['mrr']:.3f} (hybrid {result['test_hybrid']['mrr']:.3f})."]
    return "\n".join(lines + markdown_paired(result["test_paired"]))


def main(argv: list[str] | None = None) -> dict:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", default=s.index_dir)
    p.add_argument("--top-k", type=int, default=s.top_k)
    p.add_argument("--dataset", default=str(HERE / "dataset_hard.jsonl"), help="needs dev/test splits")
    p.add_argument("--extra-dev", default=str(HERE / "dataset_dev_extra.jsonl"),
                   help="more dev-only questions, pooled with the dev split; '' for none")
    p.add_argument("--rerankers", nargs="+", default=list(RERANKERS))
    p.add_argument("--candidates", type=int, nargs="+", default=[10, 20, 40])
    a = p.parse_args(argv)
    if min(a.candidates) < a.top_k:
        p.error(f"--candidates must be at least top-k ({a.top_k}), or the reranker has nothing to drop")
    rerankers = [get_reranker(n) for n in a.rerankers]
    if None in rerankers:
        p.error("--rerankers: '' and 'none' disable reranking; plain hybrid is always included")

    extra = load_dataset(Path(a.extra_dev)) if a.extra_dev else []
    if any(r.get("split") != "dev" for r in extra):
        p.error("--extra-dev must hold only dev questions, or test questions would influence the choice")

    index = HybridIndex.load(a.index)
    rows = load_dataset(Path(a.dataset))
    dev, test = filter_split(rows, "dev") + extra, filter_split(rows, "test")
    dev_base, settings = sweep(index, dev, rerankers, a.candidates, a.top_k)
    best = choose(settings)
    rr = next(r for r in rerankers if r.name == best["reranker"])
    test_base = [retrieval_case(index, r, a.top_k) for r in test]
    test_cases = [retrieval_case(index, r, a.top_k, reranker=rr, candidates=best["candidates"]) for r in test]
    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset": a.dataset, "extra_dev": a.extra_dev,
        "embedder": index.embedder.name,
        "top_k": a.top_k, "dev_hybrid": score_retrieval(dev_base, a.top_k), "settings": settings, "chosen": best,
        "test_hybrid": score_retrieval(test_base, a.top_k), "test_chosen": score_retrieval(test_cases, a.top_k),
        "test_paired": paired_compare(test_base, test_cases, a.top_k),
    }
    out = HERE / "results" / f"{result['timestamp'].replace(':', '')}-rerank-sweep.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(markdown(result))
    print(f"\nfull results: {out}")
    return result


if __name__ == "__main__":
    main()
