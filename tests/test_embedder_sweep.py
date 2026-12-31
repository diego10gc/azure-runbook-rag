"""The embedder sweep's rules, with fake embedders (no model download)."""
import numpy as np
import pytest

from evals import embedder_sweep
from evals.run_eval import load_dataset
from runbook_rag import embeddings
from runbook_rag.embeddings import HashingEmbedder
from runbook_rag.index import HybridIndex

DEV = load_dataset(embedder_sweep.HERE / "dataset_dev_extra.jsonl")
TEST2 = embedder_sweep.HERE / "dataset_test2.jsonl"


class FakeTextEmbedding:
    """Stands in for fastembed: remembers the texts and returns a vector per text."""

    def __init__(self, model):
        self.seen = []

    def embed(self, texts):
        self.seen += texts
        return [np.array([len(t), 1.0]) for t in texts]


@pytest.fixture
def fake_fastembed(monkeypatch):
    import fastembed

    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)


def test_query_instruction_is_added_to_questions_only(fake_fastembed):
    e = embeddings.get_embedder("fastembed:BAAI/bge-small-en-v1.5+query")
    e.embed(["a runbook"])
    e.embed_query("why?")
    assert e.model.seen == ["a runbook", "Represent this sentence for searching relevant passages: why?"]
    assert e.name == "fastembed:BAAI/bge-small-en-v1.5+query"  # the index stores it, so it loads the same way


def test_without_the_suffix_the_question_is_embedded_as_is(fake_fastembed):
    e = embeddings.get_embedder("fastembed")
    e.embed_query("why?")
    assert e.model.seen == ["why?"] and e.name == "fastembed:BAAI/bge-small-en-v1.5"


def test_search_embeds_the_question_as_a_query():
    class Spy(HashingEmbedder):
        queries = []

        def embed_query(self, text):
            self.queries.append(text)
            return super().embed_query(text)

    index = HybridIndex.build(embedder_sweep.CORPUS, Spy())
    index.search("terraform state lock")
    assert Spy.queries == ["terraform state lock"]


def setting(name, mrr, ms, lo=0.01):
    return {"embedder": name, "mrr": mrr, "query_p50_ms": ms, "mrr_diff_ci95": (lo, 0.2)}


def test_choose_takes_best_mrr_then_the_faster_embedder():
    rows = [setting("slow", 0.9, 30.0), setting("fast", 0.9, 5.0), setting("worse", 0.8, 1.0)]
    assert embedder_sweep.choose(rows)["embedder"] == "fast"


@pytest.mark.parametrize(("lo", "ok"), [(0.001, True), (0.0, False), (-0.02, False)])
def test_only_a_gain_with_an_interval_above_zero_earns_a_held_out_run(lo, ok):
    assert embedder_sweep.worth_confirming(setting("x", 0.9, 1.0, lo)) is ok


class Oracle(HashingEmbedder):
    """Puts each dev question next to its expected runbook; `questions` records what it was asked."""

    def __init__(self, name):
        super().__init__()
        self.name, self.questions = name, []
        self.title = {r["question"]: r["expected_docs"][0].replace("-", " ") for r in DEV}

    def embed_query(self, text):
        self.questions.append(text)
        return super().embed_query(self.title.get(text, text))


def run(tmp_path, monkeypatch, embedders, *argv):
    monkeypatch.setattr(embedder_sweep, "RESULTS", tmp_path)
    monkeypatch.setattr(embedder_sweep, "get_embedder", embedders.get)
    names = list(embedders)
    return embedder_sweep.main(["--baseline", names[0], "--embedders", *names[1:], *argv])


def test_sweep_scores_dev_questions_only(tmp_path, monkeypatch, capsys):
    base, good = HashingEmbedder(), Oracle("good")
    r = run(tmp_path, monkeypatch, {base.name: base, "good": good})
    assert r["baseline"]["n_answerable"] == 66 and r["chosen"]["embedder"] == "good"
    test = {q["question"] for q in load_dataset(TEST2)}
    test |= {q["question"] for q in load_dataset(embedder_sweep.HERE / "dataset_hard.jsonl") if q["split"] == "test"}
    assert good.questions and not test & set(good.questions)
    assert "oblique" in r["settings"][0]["by_kind"]
    assert "Picked on dev: good" in capsys.readouterr().out


def test_confirm_scores_one_embedder_against_the_baseline_on_the_second_test_set(tmp_path, monkeypatch, capsys):
    base, other = HashingEmbedder(), Oracle("other")
    r = run(tmp_path, monkeypatch, {base.name: base, "other": other}, "--confirm")
    assert r["paired"]["n"] == 84 and r["confirmed"] is (r["paired"]["mrr_diff_ci95"][0] > 0)
    assert "onfirmed" in capsys.readouterr().out


def test_confirm_takes_exactly_one_embedder(tmp_path, monkeypatch):
    fakes = {n: Oracle(n) for n in ("base", "a", "b")}
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, fakes, "--confirm")
    assert not any(f.questions for f in fakes.values())  # stopped before touching the test set
