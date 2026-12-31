"""Would another local embedding model find more, above all for questions without technical vocabulary?

    python -m evals.embedder_sweep                                    # dev questions only
    python -m evals.embedder_sweep --embedders <the pick> --confirm   # held-out, at most once

The rules, fixed before anything was scored:

1. The candidates are EMBEDDERS below, each scored as part of hybrid retrieval on the 66 answerable dev questions.
2. The pick is the best dev MRR over all kinds; on a tie, the faster model (`choose`).
3. The pick is scored on the second held-out test set only if its dev MRR gain over the current embedder has a paired
   bootstrap 95% interval above zero (`worth_confirming`). Otherwise the test set is not spent.
4. The default changes only if the same interval is above zero on that test set too.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

from evals.run_eval import (
    HERE,
    filter_split,
    load_dataset,
    markdown_paired,
    paired_compare,
    pct,
    retrieval_case,
    score_retrieval,
    score_retrieval_by_kind,
)
from runbook_rag.config import get_settings
from runbook_rag.embeddings import get_embedder
from runbook_rag.index import HybridIndex

CORPUS = HERE.parent / "corpus"
RESULTS = HERE / "results"
BASELINE = "fastembed:BAAI/bge-small-en-v1.5"
# Small enough for a CPU container. "+query" adds the search instruction from the model card, which is optional for
# bge v1.5 (so both ways are tried) and expected by the arctic models.
EMBEDDERS = (
    "fastembed:BAAI/bge-small-en-v1.5+query",
    "fastembed:BAAI/bge-base-en-v1.5",
    "fastembed:BAAI/bge-base-en-v1.5+query",
    "fastembed:snowflake/snowflake-arctic-embed-s+query",
    "fastembed:snowflake/snowflake-arctic-embed-m+query",
)


def choose(settings: list[dict]) -> dict:
    return min(settings, key=lambda s: (-round(s["mrr"], 6), s["query_p50_ms"]))


def worth_confirming(setting: dict) -> bool:
    return setting["mrr_diff_ci95"][0] > 0


def score(name: str, rows: list[dict], k: int) -> tuple[list[dict], dict]:
    index = HybridIndex.build(CORPUS, get_embedder(name))
    index.search("warm up", k=k)
    cases = [retrieval_case(index, r, k) for r in rows]
    return cases, {"embedder": name, **score_retrieval(cases, k), "by_kind": score_retrieval_by_kind(cases, k),
                   "query_p50_ms": round(statistics.median(c["latency_ms"] for c in cases), 1)}


def with_difference(setting: dict, paired: dict) -> dict:
    return setting | {"paired": paired, "mrr_diff": paired["mrr_diff"], "mrr_diff_ci95": paired["mrr_diff_ci95"]}


def sweep(baseline: str, names: list[str], k: int) -> dict:
    rows = filter_split(load_dataset(HERE / "dataset_hard.jsonl"), "dev") + load_dataset(HERE / "dataset_dev_extra.jsonl")
    base_cases, base = score(baseline, rows, k)
    settings = []
    for name in names:
        cases, s = score(name, rows, k)
        settings.append(with_difference(s, paired_compare(base_cases, cases, k)))
    best = choose(settings)
    return {"split": "dev", "top_k": k, "baseline": base, "settings": settings, "chosen": best,
            "worth_confirming": worth_confirming(best)}


def confirm(baseline: str, name: str, k: int) -> dict:
    rows = load_dataset(HERE / "dataset_test2.jsonl")
    base_cases, base = score(baseline, rows, k)
    cases, new = score(name, rows, k)
    paired = paired_compare(base_cases, cases, k)
    return {"split": "test2", "top_k": k, "baseline": base, "settings": [with_difference(new, paired)], "paired": paired,
            "confirmed": paired["mrr_diff_ci95"][0] > 0}


def markdown(r: dict) -> str:
    k, base = r["top_k"], r["baseline"]
    lines = [f"### Embedder sweep (hybrid, top-{k}, {r['split']}, {base['n_answerable']} answerable questions)", "",
             f"| embedder | hit@1 | hit@{k} | all@{k} | MRR | MRR vs current [95% CI] | oblique hit@1 / hit@{k} | search p50 |",
             "|---|---|---|---|---|---|---|---|"]
    for s in [base, *r["settings"]]:
        diff = "-"
        if "mrr_diff" in s:
            lo, hi = s["mrr_diff_ci95"]
            diff = f"{s['mrr_diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        o = s["by_kind"].get("oblique")
        lines.append(f"| {s['embedder'].removeprefix('fastembed:')} | {pct(s['hit@1'])} | {pct(s[f'hit@{k}'])} "
                     f"| {pct(s[f'all@{k}'])} | {s['mrr']:.3f} | {diff} "
                     f"| {pct(o['hit@1']) + ' / ' + pct(o[f'hit@{k}']) if o else '-'} | {s['query_p50_ms']:.0f} ms |")
    if "paired" in r:
        lines += [line.replace("Rerank vs hybrid", "New vs current embedder") for line in markdown_paired(r["paired"])]
        return "\n".join([*lines, "", "Confirmed." if r["confirmed"] else "Not confirmed: the default stays."])
    verdict = ("its interval is above zero, so it earns one held-out run (--confirm)." if r["worth_confirming"]
               else "its interval includes zero, so the held-out test set is not used and the default stays.")
    return "\n".join([*lines, "", f"Picked on dev: {r['chosen']['embedder']}; {verdict}"])


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", default=BASELINE)
    p.add_argument("--embedders", nargs="+", default=list(EMBEDDERS))
    p.add_argument("--top-k", type=int, default=get_settings().top_k)
    p.add_argument("--confirm", action="store_true", help="score one embedder on the second held-out test set")
    a = p.parse_args(argv)
    if a.confirm and len(a.embedders) != 1:
        p.error("--confirm takes exactly one --embedders value: the pick from dev")
    r = confirm(a.baseline, a.embedders[0], a.top_k) if a.confirm else sweep(a.baseline, a.embedders, a.top_k)
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{time.strftime('%Y-%m-%dT%H%M%S')}-embedder-sweep-{r['split']}.json"
    out.write_text(json.dumps(r, indent=1))
    print(markdown(r))
    print(f"\nfull results: {out}")
    return r


if __name__ == "__main__":
    main()
