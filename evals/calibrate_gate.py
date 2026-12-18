"""Calibrate the similarity gate (RAG_MIN_SIMILARITY) on dev, report it on held-out questions. Free, no LLM.

    python -m evals.calibrate_gate                       # budgets 0%, 10%, 20% false abstention on dev
    python -m evals.calibrate_gate --budgets 0 0.05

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

Small sets: 5 unanswerable questions per hard split, so recall moves in 20-point steps. Wilson 95%
intervals are printed for that reason. Writes evals/results/<time>-gate.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from evals.run_eval import filter_split, load_dataset, retrieval_case
from runbook_rag.config import get_settings
from runbook_rag.index import HybridIndex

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


def gate_metrics(cases: list[dict], threshold: float) -> dict:
    """The gate abstains when best_dense < threshold. Positives are unanswerable questions."""
    ans = [c for c in cases if c["answerable"]]
    una = [c for c in cases if not c["answerable"]]
    tp = sum(c["best_dense"] < threshold for c in una)  # unanswerable, correctly refused
    fp = sum(c["best_dense"] < threshold for c in ans)  # answerable, wrongly refused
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


def roc_auc(cases: list[dict]) -> float | None:
    """P(random answerable question scores higher than a random unanswerable one); ties count half."""
    a = [c["best_dense"] for c in cases if c["answerable"]]
    u = [c["best_dense"] for c in cases if not c["answerable"]]
    if not a or not u:
        return None
    wins = sum((x > y) + 0.5 * (x == y) for x in a for y in u)
    return round(wins / (len(a) * len(u)), 4)


def calibrate(dev: list[dict], heldout: dict[str, list[dict]], budgets: list[float]) -> dict:
    """`dev` / `heldout` are retrieval cases (dicts with `answerable` and `best_dense`)."""
    dev_scores = [c["best_dense"] for c in dev if c["answerable"]]
    rows = []
    for b in budgets:
        t = choose_threshold(dev_scores, b)
        rows.append({"budget": b, "threshold": t, "dev": gate_metrics(dev, t)}
                    | {name: gate_metrics(cases, t) for name, cases in heldout.items()})
    return {"auc": {"dev": roc_auc(dev)} | {n: roc_auc(c) for n, c in heldout.items()}, "rows": rows}


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.0f}%"


def _cell(m: dict) -> str:
    ci = m["abstention_recall_ci95"]
    rec = f"{m['abstained_unanswerable']}/{m['n_unanswerable']}" + (f" [{100 * ci[0]:.0f}-{100 * ci[1]:.0f}%]" if ci else "")
    return (f"{rec} | {_pct(m['abstention_precision'])} | "
            f"{m['abstained_answerable']}/{m['n_answerable']} ({_pct(m['false_abstention'])})")


def markdown(result: dict, embedder: str) -> str:
    names = [n for n in result["rows"][0] if n not in ("budget", "threshold")]
    auc = ", ".join(f"{n} {result['auc'][n]}" for n in names)
    lines = [f"### Similarity gate ({embedder}): threshold tuned on dev answerable questions only", "",
             f"ROC AUC of best dense similarity (answerable vs unanswerable): {auc}", ""]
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
    a = p.parse_args(argv)

    index = HybridIndex.load(a.index)
    rows = load_dataset(Path(a.dataset))

    def cases(rs: list[dict]) -> list[dict]:
        return [retrieval_case(index, r, a.top_k) for r in rs]

    dev = cases(filter_split(rows, "dev"))
    heldout = {"hard test": cases(filter_split(rows, "test"))}
    if a.holdout:
        heldout["original set"] = cases(load_dataset(Path(a.holdout)))
    result = calibrate(dev, heldout, a.budgets)
    result |= {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "embedder": index.embedder.name,
               "top_k": a.top_k, "dataset": a.dataset, "holdout": a.holdout}

    out = HERE / "results" / f"{result['timestamp'].replace(':', '')}-gate.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(markdown(result, index.embedder.name))
    print(f"full results: {out}")
    return result


if __name__ == "__main__":
    main()
