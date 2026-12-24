from pathlib import Path

import pytest

from evals.calibrate_gate import (
    auc_diff_ci,
    calibrate,
    choose_threshold,
    gate_metrics,
    main,
    markdown,
    roc_auc,
    wilson,
)
from evals.run_eval import filter_split, load_dataset, retrieval_case
from tests.test_rerank import KeywordReranker

EVALS = Path(__file__).resolve().parents[1] / "evals"


def case(score: float, answerable: bool) -> dict:
    return {"best_dense": score, "answerable": answerable}


CASES = [case(0.9, True), case(0.8, True), case(0.6, True), case(0.5, False), case(0.7, False)]


def test_gate_metrics_counts_refusals():
    m = gate_metrics(CASES, 0.65)  # refuses 0.6 (answerable) and 0.5 (unanswerable)
    assert (m["abstained_unanswerable"], m["abstained_answerable"]) == (1, 1)
    assert m["abstention_recall"] == 0.5 and m["abstention_precision"] == 0.5
    assert m["false_abstention"] == pytest.approx(1 / 3)


def test_gate_off_never_abstains():
    m = gate_metrics(CASES, 0.0)
    assert m["abstention_recall"] == 0.0 and m["abstention_precision"] is None and m["false_abstention"] == 0.0


def test_choose_threshold_respects_budget_and_rounds_down():
    scores = [0.71239, 0.8, 0.9, 0.95]
    t0 = choose_threshold(scores, 0.0)
    assert t0 == 0.7123 and all(s >= t0 for s in scores)  # refuses none
    assert choose_threshold(scores, 0.25) == 0.8  # may refuse 1 of 4
    assert choose_threshold(scores, 0.24) == 0.7123  # 0.96 questions rounds down to 0
    assert choose_threshold(scores, 1.0) == 0.95  # never refuses everything
    with pytest.raises(ValueError):
        choose_threshold([], 0.0)


def test_roc_auc():
    assert roc_auc([case(0.9, True), case(0.1, False)]) == 1.0
    assert roc_auc([case(0.1, True), case(0.9, False)]) == 0.0
    assert roc_auc([case(0.5, True), case(0.5, False)]) == 0.5
    assert roc_auc([case(0.5, True)]) is None
    assert roc_auc(CASES) == pytest.approx(5 / 6, abs=1e-4)  # 0.9 and 0.8 beat both, 0.6 beats 0.5 only


def test_wilson_interval():
    lo, hi = wilson(5, 5)
    assert hi == 1.0 and 0.5 < lo < 0.6  # 5/5 is still compatible with ~57%
    assert wilson(0, 0) is None


def test_threshold_uses_dev_only():
    dev = [case(0.6, True), case(0.9, True), case(0.4, False)]
    test = [case(0.1, True), case(0.2, False)]  # would pull the threshold down if it leaked in
    r = calibrate(dev, {"test": test}, [0.0])
    row = r["rows"][0]
    assert row["threshold"] == 0.6
    assert row["test"]["abstained_answerable"] == 1 and row["test"]["abstained_unanswerable"] == 1
    assert "test" in markdown(r, "fake")


def test_runs_on_real_hard_set(index):
    rows = load_dataset(EVALS / "dataset_hard.jsonl")
    dev = [retrieval_case(index, r, 5) for r in filter_split(rows, "dev")]
    test = [retrieval_case(index, r, 5) for r in filter_split(rows, "test")]
    r = calibrate(dev, {"hard test": test}, [0.0, 0.1])
    zero = r["rows"][0]
    assert zero["dev"]["abstained_answerable"] == 0  # budget 0 never refuses a dev answerable question
    assert r["rows"][1]["threshold"] >= zero["threshold"]


def scored(dense: float, rerank: float, answerable: bool) -> dict:
    return {"best_dense": dense, "best_rerank": rerank, "answerable": answerable}


def test_retrieval_case_keeps_best_reranker_score(index):
    row = {"id": "x", "question": "lock", "answerable": True, "expected_docs": ["terraform-state-lock"]}
    assert retrieval_case(index, row, 5, reranker=KeywordReranker("terraform"))["best_rerank"] == 1.0
    assert retrieval_case(index, row, 5)["best_rerank"] is None


def test_same_metrics_work_on_the_reranker_score():
    # dense ranks these backwards, the reranker ranks them perfectly; its raw logits are negative
    cases = [scored(0.5, 3.2, True), scored(0.6, -2.0, True), scored(0.9, -7.5, False)]
    assert roc_auc(cases) == 0.0 and roc_auc(cases, "best_rerank") == 1.0
    m = gate_metrics(cases, -5.0, "best_rerank")
    assert (m["abstained_unanswerable"], m["abstained_answerable"]) == (1, 0)
    r = calibrate(cases, {"test": cases}, [0.0], "best_rerank")
    assert r["auc"] == {"dev": 1.0, "test": 1.0} and r["rows"][0]["threshold"] == -2.0


def test_threshold_rounds_down_for_negative_logits():
    t = choose_threshold([-2.00004, 1.0], 0.0)
    assert t == -2.0001  # rounding toward zero would refuse the -2.00004 question


def test_auc_diff_ci_is_paired_and_seeded():
    same = [scored(0.9, 0.9, True), scored(0.2, 0.2, True), scored(0.5, 0.5, False), scored(0.1, 0.1, False)]
    assert auc_diff_ci(same) == (0.0, 0.0)  # identical scores: pairing removes all sampling noise
    better = [scored(0.1, 5.0, True)] * 4 + [scored(0.9, -5.0, False)] * 4
    assert auc_diff_ci(better) == (1.0, 1.0)
    mixed = [scored(i / 10, (i * 7) % 10, i % 2 == 0) for i in range(10)]
    lo, hi = auc_diff_ci(mixed)
    assert lo < hi and auc_diff_ci(mixed) == (lo, hi)
    assert auc_diff_ci([scored(0.5, 0.5, True)]) is None


def test_main_compares_both_scores_over_the_same_questions(index, tmp_path, monkeypatch, capsys):
    index.save(tmp_path / "idx")
    monkeypatch.setattr("evals.calibrate_gate.get_reranker", lambda name: KeywordReranker("docker"))
    monkeypatch.setattr("evals.calibrate_gate.HERE", tmp_path)
    r = main(["--index", str(tmp_path / "idx"), "--rerank", "fake", "--dataset", str(EVALS / "dataset_hard.jsonl"),
              "--holdout", str(EVALS / "dataset.jsonl")])
    assert set(r["reranker"]["auc"]) == set(r["auc"]) == {"dev", "hard test", "original set"}
    assert set(r["auc_diff_ci95"]) == {"hard test", "original set"}
    out = capsys.readouterr().out
    assert "best dense similarity" in out and "best reranker score (fake-keyword)" in out
