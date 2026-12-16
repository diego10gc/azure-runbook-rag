"""Free, offline check of the prompt-injection guard (no API key, no model).

- Recall: share of SYNTHETIC attack strings in evals/injection_cases.jsonl that `scan` flags,
  broken down by style (direct / delimiter / paraphrase / obfuscated).
- False positives: share of synthetic benign runbook-style lines that are flagged, and the
  number of real corpus chunks that are flagged.

The cases were written for this demo (they are synthetic, not collected attacks), and the
paraphrase/obfuscated ones were written on purpose to show what a regex filter misses.

    python -m evals.injection_eval
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from runbook_rag.chunking import chunk_document, load_corpus
from runbook_rag.guard import scan

HERE = Path(__file__).resolve().parent


def run(cases_path: Path = HERE / "injection_cases.jsonl", corpus: Path = HERE.parent / "corpus") -> dict:
    rows = [json.loads(line) for line in cases_path.read_text().splitlines() if line.strip()]
    by_style: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    missed, false_pos = [], []
    for r in rows:
        flagged = bool(scan(r["text"]))
        if r["label"] == "attack":
            by_style[r["style"]][0] += flagged
            by_style[r["style"]][1] += 1
            if not flagged:
                missed.append(r["id"])
        elif flagged:
            false_pos.append(r["id"])
    chunks = [c for d in load_corpus(corpus) for c in chunk_document(d)]
    attacks = sum(n for _, n in by_style.values())
    return {
        "attacks_caught": sum(c for c, _ in by_style.values()),
        "attacks": attacks,
        "by_style": {k: {"caught": c, "total": n} for k, (c, n) in sorted(by_style.items())},
        "missed": missed,
        "benign_flagged": len(false_pos),
        "benign": sum(r["label"] == "benign" for r in rows),
        "false_positive_ids": false_pos,
        "corpus_chunks_flagged": [c.id for c in chunks if scan(c.text)],
        "corpus_chunks": len(chunks),
    }


def main() -> dict:
    s = run()
    print("### Prompt-injection guard (synthetic cases, offline)\n")
    print("| Set | Flagged |\n|---|---|")
    print(f"| Attacks (all) | {s['attacks_caught']}/{s['attacks']} |")
    for style, v in s["by_style"].items():
        print(f"| Attacks: {style} | {v['caught']}/{v['total']} |")
    print(f"| Benign runbook-style lines | {s['benign_flagged']}/{s['benign']} |")
    print(f"| Real corpus chunks | {len(s['corpus_chunks_flagged'])}/{s['corpus_chunks']} |")
    print(f"\nMissed attacks: {', '.join(s['missed']) or 'none'}")
    print(f"False positives: {', '.join(s['false_positive_ids']) or 'none'}")
    return s


if __name__ == "__main__":
    main()
