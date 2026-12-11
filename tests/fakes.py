"""Fake generator: no network, no cost. Answers with the first retrieved chunk."""
from __future__ import annotations

from runbook_rag.llm import Generation
from runbook_rag.models import Claim, RagAnswer


class FakeGenerator:
    model = "fake"

    def __init__(self, status: str = "answered", bad_citation: bool = False):
        self.status = status
        self.bad_citation = bad_citation
        self.calls = 0

    def generate(self, question, hits, prompt_version):
        self.calls += 1
        if self.status == "unknown":
            return Generation(RagAnswer(status="unknown", answer="Not covered.", claims=[]))
        src = [hits[0].chunk.id] + (["made-up#9"] if self.bad_citation else [])
        return Generation(
            RagAnswer(status="answered", answer=hits[0].chunk.text, claims=[Claim(text="x", sources=src)]),
            input_tokens=100, output_tokens=20,
        )
