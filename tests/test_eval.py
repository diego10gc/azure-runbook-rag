import json
from pathlib import Path

from evals.run_eval import (
    bootstrap_ci,
    fact_present,
    filter_split,
    load_dataset,
    score_generation,
    score_retrieval,
    score_retrieval_by_kind,
)

EVALS = Path(__file__).resolve().parents[1] / "evals"
CORPUS = Path(__file__).resolve().parents[1] / "corpus"


def test_fact_alternatives():
    assert fact_present("svc.sh|service", "Start the Windows service")
    assert not fact_present("fetchDepth", "set depth to zero")


def test_score_retrieval():
    cases = [
        {"answerable": True, "rank": 1, "best_dense": 0.8},
        {"answerable": True, "rank": 2, "best_dense": 0.7},
        {"answerable": True, "rank": None, "best_dense": 0.6},
        {"answerable": False, "rank": None, "best_dense": 0.4},
    ]
    s = score_retrieval(cases, 5)
    assert round(s["hit@1"], 3) == 0.333 and round(s["hit@5"], 3) == 0.667 and s["mrr"] == 0.5


def test_score_generation():
    base = dict(latency_ms=10, input_tokens=1, output_tokens=1, invalid_citations=[])
    cases = [
        dict(answerable=True, status="answered", facts_ok=True, cites_expected=True, verdicts=["supported", "unsupported"], **base),
        dict(answerable=True, status="unknown", facts_ok=False, cites_expected=False, **base),
        dict(answerable=False, status="unknown", facts_ok=True, cites_expected=False, **base),
        dict(answerable=False, status="answered", facts_ok=True, cites_expected=False, verdicts=["supported"], **base),
    ]
    g = score_generation(cases)
    assert g["task_success"] == 0.5
    assert g["abstention_recall"] == 0.5 and g["abstention_precision"] == 0.5
    assert g["answered_unanswerable"] == 1
    assert round(g["hallucination_rate"], 3) == 0.333


def test_score_retrieval_all_expected_docs_and_cis():
    cases = [
        {"answerable": True, "rank": 1, "best_dense": 0.8, "expected": ["a", "b"], "docs": ["a", "x", "b"]},
        {"answerable": True, "rank": 1, "best_dense": 0.8, "expected": ["a", "b"], "docs": ["a", "x", "y"]},
        {"answerable": True, "rank": 3, "best_dense": 0.7, "expected": ["c"], "docs": ["x", "y", "c"]},
    ]
    s = score_retrieval(cases, 3)
    # all@k: every expected runbook is in the top-k (the multi-runbook case needs both)
    assert round(s["all@3"], 3) == 0.667
    lo, hi = s["ci95"]["hit@1"]
    assert 0.0 <= lo <= s["hit@1"] <= hi <= 1.0


def test_bootstrap_ci_is_deterministic_and_degenerate_when_constant():
    vals = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    assert bootstrap_ci(vals, seed=0) == bootstrap_ci(vals, seed=0)
    lo, hi = bootstrap_ci(vals, seed=0)
    assert lo < sum(vals) / len(vals) < hi
    assert bootstrap_ci([1.0] * 5) == (1.0, 1.0)
    assert bootstrap_ci([]) is None


def test_score_retrieval_by_kind_groups_answerable_questions():
    cases = [
        {"answerable": True, "kind": "typo", "rank": 1, "best_dense": 0.5},
        {"answerable": True, "kind": "typo", "rank": None, "best_dense": 0.5},
        {"answerable": True, "kind": "paraphrase", "rank": 2, "best_dense": 0.5},
        {"answerable": False, "kind": "near_miss", "rank": None, "best_dense": 0.3},
    ]
    by = score_retrieval_by_kind(cases, 5)
    assert set(by) == {"typo", "paraphrase"}
    assert by["typo"]["hit@1"] == 0.5 and by["typo"]["n_answerable"] == 2


def test_filter_split():
    rows = [{"id": "a", "split": "dev"}, {"id": "b", "split": "test"}, {"id": "c"}]
    assert [r["id"] for r in filter_split(rows, "dev")] == ["a"]
    assert [r["id"] for r in filter_split(rows, "test")] == ["b"]
    assert [r["id"] for r in filter_split(rows, "all")] == ["a", "b", "c"]


def test_hard_dataset_is_well_formed():
    rows = load_dataset(EVALS / "dataset_hard.jsonl")
    corpus_ids = {p.stem for p in CORPUS.glob("*.md")} - {"README"}
    assert len(rows) == 70
    assert len({r["id"] for r in rows}) == 70
    assert len({r["question"] for r in rows}) == 70
    assert all(r["synthetic"] is True for r in rows)
    for r in rows:
        assert r["split"] in {"dev", "test"}
        assert r["kind"] in {"paraphrase", "typo", "multi", "near_miss"}
        assert r["answerable"] == bool(r["expected_docs"]) == (r["kind"] != "near_miss")
        assert set(r["expected_docs"]) <= corpus_ids
        if r["kind"] == "multi":
            assert len(r["expected_docs"]) == 2
    # Each kind is split evenly, so dev and test have the same mix.
    for kind in {r["kind"] for r in rows}:
        dev = sum(r["kind"] == kind and r["split"] == "dev" for r in rows)
        test = sum(r["kind"] == kind and r["split"] == "test" for r in rows)
        assert dev == test
    # No question in the hard set duplicates one in the original set.
    original = {json.loads(line)["question"] for line in (EVALS / "dataset.jsonl").read_text().splitlines() if line}
    assert not original & {r["question"] for r in rows}


def test_hard_dataset_key_facts_are_in_the_expected_runbooks():
    """Label sanity: each key fact must be findable in at least one expected runbook,
    otherwise the question is mislabelled (or the fact can never be grounded)."""
    rows = load_dataset(EVALS / "dataset_hard.jsonl")
    bad = []
    for r in rows:
        text = " ".join((CORPUS / f"{d}.md").read_text() for d in r["expected_docs"])
        bad += [(r["id"], f) for f in r["key_facts"] if not fact_present(f, text)]
    assert not bad, bad


def test_hard_dataset_test_split_has_30_answerable():
    rows = filter_split(load_dataset(EVALS / "dataset_hard.jsonl"), "test")
    assert sum(r["answerable"] for r in rows) == 30
