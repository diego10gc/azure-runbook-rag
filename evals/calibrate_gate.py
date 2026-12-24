"""Calibrate the similarity gate (RAG_MIN_SIMILARITY) on dev, report it on held-out questions. Free, no LLM.

    python -m evals.calibrate_gate                       # budgets 0%, 10%, 20% false abstention on dev
    python -m evals.calibrate_gate --budgets 0 0.05
    python -m evals.calibrate_gate --rerank fastembed    # also try the cross-encoder score as the gate

The gate answers "unknown" without calling the LLM when the best dense similarity among the
retrieved chunks is below a threshold. Too low and it never fires; too high and it blocks
questions the runbooks do answer. So the threshold is a business choice ("how many answerable
questions may we refuse?"), and this script turns that budget into a number:

1. On the hard set's **dev** split only, take the answerable questions' best similarity and pick
   the highest threshold that refuses at most `budget` of them.
2. Freeze it and report gate-only abstention recall / precision / false abstention on the hard
   **test** split and on the original 44-question set (neither was used to pick the threshold).
3. Report ROC AUC of the score on each set: threshold-free, it says whether *any* threshold
   could separate answerable from unanswerable questions.

With --rerank, the same steps run on the best cross-encoder score over the reranked candidates, on the
same questions, plus a paired bootstrap interval for the difference in ROC AUC. That answers "would the
reranker make a better gate?" before any gate code is added to the pipeline.

Small sets: 5 unanswerable questions per hard split, so recall moves in 20-point steps. Wilson 95%
intervals are printed for that reason. Writes evals/results/<time>-gate.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from evals.run_eval import filter_split, load_dataset, retrieval_case
from runbook_rag.config import get_settings
from runbook_rag.index import HybridIndex
from runbook_rag.rerank import get_reranker

HERE = Path(__file__).parent


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score 95% interval for k successes out of n (well-behaved at 0/n and n/n)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


def gate_metrics(cases: list[dict], threshold: float, key: str = "best_dense") -> dict:
    """The gate abstains when the score under `key` is below the threshold. Positives are unanswerable questions."""
    ans = [c for c in cases if c["answerable"]]
    una = [c for c in cases if not c["answerable"]]
    tp = sum(c[key] < threshold for c in una)  # unanswerable, correctly refused
    fp = sum(c[key] < threshold for c in ans)  # answerable, wrongly refused
    return {
        "threshold": threshold, "n_answerable": len(ans), "n_unanswerable": len(una),
        "abstained_unanswerable": tp, "abstained_answerable": fp,
        "abstention_recall": tp / len(una) if una else None,
        "abstention_recall_ci95": wilson(tp, len(una)),
        "abstention_precision": tp / (tp + fp) if tp + fp else None,
        "false_abstention": fp / len(ans) if ans else None,
        "false_abstention_ci95": wilson(fp, len(ans)),
    }


def choose_threshold(answerable_scores: list[float], max_false_abstention: float) -> float:
    """Highest threshold that refuses at most `max_false_abstention` of these answerable questions.

    Rounded *down* to 4 decimals so the stored value never refuses the question it sits on.
    Uses answerable scores only: the unanswerable dev questions are too few (5) to tune on and
    are kept for reading the dev result.
    """
    if not answerable_scores:
        raise ValueError("need at least one answerable question to calibrate on")
    s = sorted(answerable_scores)
    allowed = math.floor(max_false_abstention * len(s) + 1e-9)
    if allowed >= len(s):
        allowed = len(s) - 1
    return math.floor(s[allowed] * 10_000) / 10_000


def roc_auc(cases: list[dict], key: str = "best_dense") -> float | None:
    """P(random answerable question scores higher than a random unanswerable one); ties count half."""
    a = [c[key] for c in cases if c["answerable"]]
    u = [c[key] for c in cases if not c["answerable"]]
    if not a or not u:
        return None
    wins = sum((x > y) + 0.5 * (x == y) for x in a for y in u)
    return round(wins / (len(a) * len(u)), 4)


def auc_diff_ci(cases: list[dict], n_boot: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """Bootstrap 95% CI for AUC(reranker) - AUC(dense), resampling questions within each class.

    Paired: each resampled question brings both of its scores, so difficulty shared by the two
    scores cancels out. With 5 unanswerable questions the interval is wide, and that is the point.
    """
    ans = [c for c in cases if c["answerable"]]
    una = [c for c in cases if not c["answerable"]]
    if not ans or not una:
        return None
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = rng.choices(ans, k=len(ans)) + rng.choices(una, k=len(una))
        diffs.append(roc_auc(sample, "best_rerank") - roc_auc(sample))
    diffs.sort()
    return round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot) - 1], 4)


def calibrate(dev: list[dict], heldout: dict[str, list[dict]], budgets: list[float], key: str = "best_dense") -> dict:
    """`dev` / `heldout` are retrieval cases (dicts with `answerable` and the score named by `key`)."""
    dev_scores = [c[key] for c in dev if c["answerable"]]
    rows = []
    for b in budgets:
        t = choose_threshold(dev_scores, b)
        rows.append({"budget": b, "threshold": t, "dev": gate_metrics(dev, t, key)}
                    | {name: gate_metrics(cases, t, key) for name, cases in heldout.items()})
    return {"auc": {"dev": roc_auc(dev, key)} | {n: roc_auc(c, key) for n, c in heldout.items()}, "rows": rows}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _cell(m: dict) -> str:
    ci = m["abstention_recall_ci95"]
    rec = f"{m['abstained_unanswerable']}/{m['n_unanswerable']}" + (f" [{100 * ci[0]:.0f}-{100 * ci[1]:.0f}%]" if ci else "")
    return (f"{rec} | {_pct(m['abstention_precision'])} | "
            f"{m['abstained_answerable']}/{m['n_answerable']} ({_pct(m['false_abstention'])})")


def markdown(result: dict, embedder: str, score: str = "best dense similarity") -> str:
    names = [n for n in result["rows"][0] if n not in ("budget", "threshold")]
    auc = ", ".join(f"{n} {result['auc'][n]}" for n in names)
    lines = [f"### Gate on {score} ({embedder}): threshold tuned on dev answerable questions only", "",
             f"ROC AUC of {score} (answerable vs unanswerable): {auc}", ""]
    for n in names:
        lines += [f"**{n}**", "", "| false-abstention budget | threshold | unanswerable refused [95% CI] | precision "
                  "| answerable refused |", "|---|---|---|---|---|"]
        lines += [f"| {_pct(r['budget'])} | {r['threshold']:.4f} | {_cell(r[n])} |" for r in result["rows"]]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", default=s.index_dir)
    p.add_argument("--top-k", type=int, default=s.top_k)
    p.add_argument("--dataset", default=str(HERE / "dataset_hard.jsonl"), help="needs dev/test splits")
    p.add_argument("--holdout", default=str(HERE / "dataset.jsonl"), help="extra set never used for tuning")
    p.add_argument("--budgets", type=float, nargs="+", default=[0.0, 0.1, 0.2],
                   help="max share of dev answerable questions the gate may refuse")
    p.add_argument("--rerank", default="", help="also calibrate on a cross-encoder score, e.g. fastembed")
    a = p.parse_args(argv)

    index = HybridIndex.load(a.index)
    rows = load_dataset(Path(a.dataset))
    dev = filter_split(rows, "dev")
    heldout = {"hard test": filter_split(rows, "test")}
    if a.holdout:
        heldout["original set"] = load_dataset(Path(a.holdout))

    def cases(rs: list[dict], reranker=None) -> list[dict]:
        return [retrieval_case(index, r, a.top_k, reranker=reranker, candidates=s.rerank_candidates) for r in rs]

    dense_dev, dense_held = cases(dev), {n: cases(rs) for n, rs in heldout.items()}
    result = calibrate(dense_dev, dense_held, a.budgets)
    result |= {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "embedder": index.embedder.name,
               "top_k": a.top_k, "dataset": a.dataset, "holdout": a.holdout}

    reports = [markdown(result, index.embedder.name)]
    if reranker := get_reranker(a.rerank):
        # Dense scores come from the plain hybrid run (what today's gate sees), not from the reranked top k.
        def paired(rs: list[dict], dense: list[dict]) -> list[dict]:
            return [d | {"best_rerank": c["best_rerank"]} for d, c in zip(dense, cases(rs, reranker), strict=True)]

        held = {n: paired(rs, dense_held[n]) for n, rs in heldout.items()}
        rr = calibrate(paired(dev, dense_dev), held, a.budgets, "best_rerank")
        result |= {"reranker": rr | {"name": reranker.name}, "auc_diff_ci95": {n: auc_diff_ci(c) for n, c in held.items()}}
        reports.append(markdown(rr, index.embedder.name, f"best reranker score ({reranker.name})"))
        reports += [f"AUC difference on {n} (reranker - dense): {rr['auc'][n] - result['auc'][n]:+.3f}, "
                    f"paired bootstrap 95% CI {ci[0]:+.3f} to {ci[1]:+.3f}"
                    for n, ci in result["auc_diff_ci95"].items() if ci]

    out = HERE / "results" / f"{result['timestamp'].replace(':', '')}-gate.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print("\n".join(reports))
    print(f"full results: {out}")
    return result


if __name__ == "__main__":
    main()
