"""Access control on /ask: optional API key and a requests-per-minute limit, both checked before the LLM is called."""
import logging

import pytest
from fastapi.testclient import TestClient

from runbook_rag import api
from runbook_rag.access import RateLimiter, key_matches
from runbook_rag.config import Settings
from runbook_rag.pipeline import RagPipeline
from tests.fakes import FakeGenerator

Q = {"question": "terraform force-unlock state lock"}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def make_client(index):
    """Start the app with a fake LLM, the given settings and a limiter on a manual clock."""
    clients = []

    def _make(limit=0, clock=None, **settings):
        gen = FakeGenerator()
        pipe = RagPipeline(index, gen, Settings(min_similarity=0, **settings))
        limiter = RateLimiter(limit, clock=clock or Clock())
        api.app.dependency_overrides[api.get_pipeline] = lambda: pipe
        api.app.dependency_overrides[api.get_limiter] = lambda: limiter
        api.METRICS.reset()
        client = TestClient(api.app)
        client.__enter__()
        clients.append(client)
        return client, gen

    yield _make
    for c in clients:
        c.__exit__(None, None, None)
    api.app.dependency_overrides.clear()


def test_limiter_blocks_over_the_limit_and_says_when_to_retry():
    clock = Clock()
    rl = RateLimiter(2, clock=clock)
    assert rl.try_acquire() is None
    clock.now += 20
    assert rl.try_acquire() is None
    assert rl.try_acquire() == 40  # the first call leaves the 60 s window in 40 s
    clock.now += 40
    assert rl.try_acquire() is None


def test_rejected_calls_do_not_extend_the_block():
    clock = Clock()
    rl = RateLimiter(1, clock=clock)
    rl.try_acquire()
    for _ in range(5):
        clock.now += 10
        assert rl.try_acquire() is not None
    clock.now += 10
    assert rl.try_acquire() is None


def test_limit_zero_is_unlimited_and_negative_is_rejected():
    rl = RateLimiter(0)
    assert all(rl.try_acquire() is None for _ in range(100))
    with pytest.raises(ValueError):
        RateLimiter(-1)


@pytest.mark.parametrize("given,ok", [("s3cret", True), ("wrong", False), ("", False), (None, False), ("clé", False)])
def test_key_matches(given, ok):
    assert key_matches(given, "s3cret") is ok


def test_ask_needs_the_key_when_one_is_configured(make_client):
    client, gen = make_client(ask_api_key="s3cret")
    missing = client.post("/ask", json=Q)
    assert missing.status_code == 401 and "X-API-Key" in missing.json()["detail"]
    assert client.post("/ask", json=Q, headers={"X-API-Key": "wrong"}).status_code == 401
    assert gen.calls == 0
    assert client.post("/ask", json=Q, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert gen.calls == 1
    assert 'rag_ask_rejected_total{reason="auth"} 2' in client.get("/metrics").text


def test_search_and_health_stay_open_with_a_key(make_client):
    client, _ = make_client(ask_api_key="s3cret")
    assert client.post("/search", json=Q).status_code == 200
    assert client.get("/health").json()["ask_auth"] is True


def test_ask_over_the_limit_is_429_and_never_reaches_the_llm(make_client):
    clock = Clock()
    client, gen = make_client(limit=1, clock=clock)
    assert client.post("/ask", json=Q).status_code == 200
    r = client.post("/ask", json=Q)
    assert r.status_code == 429 and r.headers["Retry-After"] == "60"
    assert gen.calls == 1
    assert 'rag_ask_rejected_total{reason="rate_limit"} 1' in client.get("/metrics").text
    clock.now += 60
    assert client.post("/ask", json=Q).status_code == 200


def test_unauthenticated_and_invalid_calls_do_not_use_up_the_limit(make_client):
    client, _ = make_client(limit=1, ask_api_key="s3cret")
    key = {"X-API-Key": "s3cret"}
    assert client.post("/ask", json=Q).status_code == 401
    assert client.post("/ask", json={"question": ""}, headers=key).status_code == 422
    assert client.post("/ask", json=Q, headers=key).status_code == 200


def test_settings_strip_the_key_and_refuse_a_blank_one(monkeypatch):
    monkeypatch.setenv("RAG_ASK_API_KEY", "s3cret\n")  # a secret stored from a file often ends in a newline
    assert Settings().ask_api_key == "s3cret"
    monkeypatch.setenv("RAG_ASK_API_KEY", " \n")
    with pytest.raises(ValueError):  # fail closed: a broken secret must not silently open /ask
        Settings()
    monkeypatch.setenv("RAG_ASK_API_KEY", "")
    assert Settings().ask_api_key == ""


def test_startup_warns_when_answers_are_on_without_a_key(make_client, caplog):
    with caplog.at_level(logging.WARNING, logger="runbook_rag"):
        make_client(ask_api_key="s3cret")
        make_client(answers=False)
        assert "ask_unprotected" not in caplog.text
        make_client()
        assert "ask_unprotected" in caplog.text
