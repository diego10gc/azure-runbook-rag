from evals.run_eval import fact_present, score_generation, score_retrieval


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
