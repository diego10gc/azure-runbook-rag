import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from evals.run_eval import (
    bootstrap_ci,
    fact_present,
    filter_split,
    load_dataset,
    markdown,
    mcnemar_exact,
    paired_compare,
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


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(2, 0) == 0.5  # 2 * 0.5**2: two wins and no losses prove nothing
    assert mcnemar_exact(6, 0) == 0.0312  # 2 * 0.5**6: the smallest clean sweep below 0.05
    assert mcnemar_exact(3, 5) == mcnemar_exact(5, 3)
    assert mcnemar_exact(4, 4) == 1.0  # capped at 1


def _case(id_, rank, docs, expected=("a",), answerable=True):
    return {"id": id_, "answerable": answerable, "rank": rank, "docs": docs, "expected": list(expected), "best_dense": 0.5}


def test_paired_compare_counts_fixed_and_broken_questions():
    base = [_case("q1", 2, ["x", "a"]), _case("q2", 1, ["a", "x"]), _case("q3", None, ["x", "y"]),
            _case("n1", None, ["x"], (), answerable=False)]
    new = [_case("q1", 1, ["a", "x"]), _case("q2", 2, ["x", "a"]), _case("q3", 2, ["x", "a"]),
           _case("n1", None, ["y"], (), answerable=False)]
    c = paired_compare(base, new, 2)
    assert c["n"] == 3  # unanswerable questions have no rank to compare
    assert (c["hit@1"]["fixed"], c["hit@1"]["broke"]) == (["q1"], ["q2"])
    assert (c["hit@2"]["fixed"], c["hit@2"]["broke"]) == (["q3"], [])
    assert c["all@2"]["fixed"] == ["q3"]
    assert c["hit@2"]["p"] == 1.0
    assert round(c["mrr_diff"], 4) == round((0.5 - 0.5 + 0.5) / 3, 4)
    lo, hi = c["mrr_diff_ci95"]
    assert lo <= c["mrr_diff"] <= hi


def test_paired_compare_rejects_different_questions():
    with pytest.raises(ValueError):
        paired_compare([_case("q1", 1, ["a"])], [_case("q2", 1, ["a"])], 1)


def test_markdown_shows_the_paired_comparison():
    cases = [_case("q1", 2, ["x", "a"])]
    better = [_case("q1", 1, ["a", "x"])]
    text = markdown({"retrieval": score_retrieval(cases, 2), "top_k": 2, "embedder": "e",
                     "rerank_paired": paired_compare(cases, better, 2)})
    assert "| hit@1 | 1 (q1) | 0 | 1.0 |" in text


def test_extra_dev_questions_are_well_formed_and_dev_only():
    rows = load_dataset(EVALS / "dataset_dev_extra.jsonl")
    hard = load_dataset(EVALS / "dataset_hard.jsonl")
    original = load_dataset(EVALS / "dataset.jsonl")
    assert len(rows) == 36
    assert all(r["split"] == "dev" and r["synthetic"] is True and r["answerable"] for r in rows)
    assert Counter(r["kind"] for r in rows) == {"distractor": 12, "oblique": 12, "detail": 12}
    for field in ("id", "question"):  # the sweep pools these with the hard dev split
        values = [r[field] for r in [*rows, *hard, *original]]
        assert len(set(values)) == len(values)
    # One right runbook each, and every runbook is the answer at least once.
    assert all(len(r["expected_docs"]) == 1 for r in rows)
    assert {r["expected_docs"][0] for r in rows} == {p.stem for p in CORPUS.glob("*.md")} - {"README"}
    for r in rows:
        text = (CORPUS / f"{r['expected_docs'][0]}.md").read_text()
        assert all(fact_present(f, text) for f in r["key_facts"]), r["id"]


def test_the_test_split_is_frozen():
    """Reported numbers come from these questions. A new hash means the README results no longer apply."""
    rows = filter_split(load_dataset(EVALS / "dataset_hard.jsonl"), "test")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    assert digest == "920c5d2395f32ea5eac002ff6cc6706b92ea392743df24ff85640217a33af32c"


def _words(question: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", question.lower()))


def test_second_test_set_is_well_formed_and_balanced():
    rows = load_dataset(EVALS / "dataset_test2.jsonl")
    runbooks = {p.stem for p in CORPUS.glob("*.md")} - {"README"}
    assert all(r["split"] == "test" and r["synthetic"] is True and r["answerable"] for r in rows)
    # One question of each kind per runbook, so no runbook or style dominates the average.
    cells = Counter((r["expected_docs"][0], r["kind"]) for r in rows if len(r["expected_docs"]) == 1)
    assert cells == Counter((d, k) for d in runbooks for k in ("symptom", "distractor", "oblique", "detail"))
    assert len(rows) == 84
    for r in rows:
        text = (CORPUS / f"{r['expected_docs'][0]}.md").read_text()
        assert r["key_facts"] and all(fact_present(f, text) for f in r["key_facts"]), r["id"]


def test_second_test_set_is_fresh():
    """A near copy of a question used for tuning would not be held out."""
    rows = load_dataset(EVALS / "dataset_test2.jsonl")
    seen = [r for f in ("dataset", "dataset_hard", "dataset_dev_extra") for r in load_dataset(EVALS / f"{f}.jsonl")]
    assert not {r["id"] for r in rows} & {r["id"] for r in seen}
    for i, r in enumerate(rows):
        a = _words(r["question"])
        for other in [*seen, *rows[:i]]:
            b = _words(other["question"])
            assert len(a & b) / len(a | b) < 0.5, (r["id"], other["id"])


def test_the_second_test_set_is_frozen():
    """Committed before it was first scored, and must not change afterwards."""
    rows = load_dataset(EVALS / "dataset_test2.jsonl")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    assert digest == "d31f5a05983a64d19ad266580dfac05e9984f781c9f97f2b0d223632333da8ec"


def _pair_half(pair: str) -> str:
    """Which question of a pair (a or b) goes to dev: the parity of a hash, so nobody picked it."""
    return "ab"[int(hashlib.sha256(pair.encode()).hexdigest(), 16) % 2]


def test_paired_dev_and_test_sets_are_the_two_halves_of_one_draw():
    """Same recipe, same author, same day, split by a coin: a dev result should then predict a test result."""
    dev, test = (load_dataset(EVALS / f"{f}.jsonl") for f in ("dataset_dev2", "dataset_test3"))
    runbooks = {p.stem for p in CORPUS.glob("*.md")} - {"README"}
    cells = Counter((d, k) for d in runbooks for k in ("symptom", "distractor", "oblique", "detail"))
    for rows, split in ((dev, "dev"), (test, "test")):
        assert all(r["split"] == split and r["synthetic"] is True and r["answerable"] for r in rows)
        assert Counter((r["expected_docs"][0], r["kind"]) for r in rows if len(r["expected_docs"]) == 1) == cells
        assert len(rows) == 84
    for d, t in zip(dev, test, strict=True):
        pair = d["id"][:-1]
        assert t["id"][:-1] == pair and {d["id"][-1], t["id"][-1]} == {"a", "b"}
        assert (d["kind"], d["expected_docs"]) == (t["kind"], t["expected_docs"])
        assert d["id"][-1] == _pair_half(pair), pair


def test_paired_sets_are_fresh_and_their_key_facts_are_in_the_runbook():
    rows = [r for f in ("dataset_dev2", "dataset_test3") for r in load_dataset(EVALS / f"{f}.jsonl")]
    older = ("dataset", "dataset_hard", "dataset_dev_extra", "dataset_test2")
    seen = [r for f in older for r in load_dataset(EVALS / f"{f}.jsonl")]
    assert not {r["id"] for r in rows} & {r["id"] for r in seen}
    for i, r in enumerate(rows):
        text = (CORPUS / f"{r['expected_docs'][0]}.md").read_text()
        assert r["key_facts"] and all(fact_present(f, text) for f in r["key_facts"]), r["id"]
        a = _words(r["question"])
        for other in [*seen, *rows[:i]]:
            b = _words(other["question"])
            assert len(a & b) / len(a | b) < 0.5, (r["id"], other["id"])


def test_the_paired_sets_are_frozen():
    """Committed before either was scored. dataset_test3 stays unscored until a setting picked on dev needs confirming."""
    digests = {f: hashlib.sha256(json.dumps(load_dataset(EVALS / f"{f}.jsonl"), sort_keys=True).encode()).hexdigest()
               for f in ("dataset_dev2", "dataset_test3")}
    assert digests == {
        "dataset_dev2": "8834560601025e98b9420ba626284f3e0dda00ced13658501f16c8ce8253b1a8",
        "dataset_test3": "13ab7f11207f6f7293c100d6ade31a9cac9492fcfa15f5f996da857c1b1d9e20",
    }
