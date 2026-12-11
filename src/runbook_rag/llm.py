"""LLM generation behind a small interface, so tests (and other providers) can swap it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .models import RagAnswer
from .prompts import PROMPTS, USER_TEMPLATE, render_sources

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Generation:
    answer: RagAnswer
    input_tokens: int = 0
    output_tokens: int = 0
    refused: bool = False


class Generator(Protocol):
    model: str

    def generate(self, question: str, hits: list, prompt_version: str) -> Generation: ...


class ClaudeGenerator:
    """Claude with structured output. The zero-arg client reads ANTHROPIC_API_KEY
    (or an `ant auth login` profile)."""

    def __init__(self, model: str, effort: str = "low", client=None):
        import anthropic

        self.model = model
        self.effort = effort
        self.client = client or anthropic.Anthropic()

    def generate(self, question: str, hits: list, prompt_version: str) -> Generation:
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=PROMPTS[prompt_version],
            messages=[{"role": "user", "content": USER_TEMPLATE.format(sources=render_sources(hits), question=question)}],
            output_format=RagAnswer,
            output_config={"effort": self.effort},
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        usage = getattr(resp, "usage", None)
        tokens = dict(
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return Generation(
                RagAnswer(status="unknown", answer="The model returned no answer.", claims=[]), refused=True, **tokens
            )
        return Generation(resp.parsed_output, **tokens)
