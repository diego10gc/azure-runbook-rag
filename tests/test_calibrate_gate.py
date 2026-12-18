from pathlib import Path

import pytest

from evals.calibrate_gate import calibrate, choose_threshold, gate_metrics, markdown, roc_auc, wilson
from evals.run_eval import filter_split, load_dataset, retrieval_case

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
