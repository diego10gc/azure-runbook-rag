"""The sweep's selection logic, with fake rerankers (no model download)."""
import pytest

from evals import rerank_sweep
from evals.run_eval import filter_split, load_dataset
from tests.test_rerank import KeywordReranker

DATASET = rerank_sweep.HERE / "dataset_hard.jsonl"
EXTRA = rerank_sweep.HERE / "dataset_dev_extra.jsonl"
HARD = load_dataset(DATASET) + load_dataset(EXTRA)


def setting(name, mrr, ms):
    return {"reranker": name, "mrr": mrr, "latency_p50_ms": ms}


def test_choose_takes_best_mrr_then_the_cheaper_setting():
    rows = [setting("slow", 0.9, 300.0), setting("fast", 0.9, 100.0), setting("worse", 0.8, 10.0)]
    assert rerank_sweep.choose(rows)["reranker"] == "fast"


class Oracle:
    """Fake cross-encoder that puts the expected runbooks first; `flip` makes it put them last."""

    def __init__(self, index, name, flip=False):
        self.name, self.sign, self.pools = name, -1.0 if flip else 1.0, []
        self.docs = {c.text: c.doc_id for c in index.chunks}
        self.expected = {r["question"]: r["expected_docs"] for r in HARD}

    def score(self, query, texts):
        self.pools.append((query, len(texts)))
        return [self.sign * float(self.docs.get(t) in self.expected.get(query, [])) for t in texts]


def run(index, tmp_path, monkeypatch, rerankers, *argv):
    index.save(tmp_path / "idx")
    monkeypatch.setattr(rerank_sweep, "HERE", tmp_path)
    monkeypatch.setattr(rerank_sweep, "get_reranker", rerankers.get)
    return rerank_sweep.main(["--index", str(tmp_path / "idx"), "--dataset", str(DATASET), "--extra-dev", str(EXTRA),
                              "--rerankers", *rerankers, *argv])


def test_only_the_setting_picked_on_dev_touches_the_test_split(index, tmp_path, monkeypatch, capsys):
    good, bad = Oracle(index, "good"), Oracle(index, "bad", flip=True)
    r = run(index, tmp_path, monkeypatch, {"good": good, "bad": bad}, "--candidates", "10", "20")
    assert len(r["settings"]) == 4 and r["chosen"]["reranker"] == "good"
    test_questions = {q["question"] for q in filter_split(HARD, "test")}
    assert not any(q in test_questions for q, _ in bad.pools)
    seen = [n for q, n in good.pools if q in test_questions]
    assert len(seen) == len(test_questions) and max(seen) <= r["chosen"]["candidates"]
    assert r["test_paired"]["n"] == r["test_chosen"]["n_answerable"] == 30
    extra = {q["question"] for q in load_dataset(EXTRA)}
    assert extra <= {q for q, _ in bad.pools}  # the extra dev questions take part in the choice
    assert r["dev_hybrid"]["n_answerable"] == 30 + len(extra)
    out = capsys.readouterr().out
    assert "Picked on dev: good" in out and "exact McNemar" in out


def test_candidate_count_reaches_the_reranker(index, tmp_path, monkeypatch):
    rr = KeywordReranker("agent")
    run(index, tmp_path, monkeypatch, {"x": rr}, "--candidates", "10", "40")
    assert max(n for _, n in rr.calls) > 20 and 10 in {n for _, n in rr.calls}


@pytest.mark.parametrize("argv", [["--candidates", "3"], ["--rerankers", "none"]])
def test_settings_that_cannot_work_are_rejected(argv):
    with pytest.raises(SystemExit):
        rerank_sweep.main(argv)


def test_extra_dev_can_be_left_out(index, tmp_path, monkeypatch):
    r = run(index, tmp_path, monkeypatch, {"x": KeywordReranker("agent")}, "--candidates", "10", "--extra-dev", "")
    assert r["dev_hybrid"]["n_answerable"] == 30


def test_extra_dev_file_with_test_questions_is_rejected(index, tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(index, tmp_path, monkeypatch, {"x": KeywordReranker("agent")}, "--extra-dev", str(DATASET))
    assert "only dev questions" in capsys.readouterr().err
