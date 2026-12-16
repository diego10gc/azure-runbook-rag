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


class RecordingGenerator(FakeGenerator):
    """Renders the real user prompt (as ClaudeGenerator would) and keeps it for assertions."""

    def __init__(self):
        super().__init__()
        self.prompts: list[str] = []

    def generate(self, question, hits, prompt_version):
        from runbook_rag.prompts import render_user

        self.prompts.append(render_user(question, hits))
        return super().generate(question, hits, prompt_version)
