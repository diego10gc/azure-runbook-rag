"""LLM-as-judge for groundedness: is each claim supported by the sources it cites?"""
from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

JUDGE_SYSTEM = """You check whether claims are supported by source text. For each claim, read ONLY
the source text given with it. Verdict "supported" if the source states it or it follows
directly; "unsupported" if the source does not say it, says something different, or no
source is given. Do not use outside knowledge: a true claim with no support in the source
is "unsupported"."""


class Verdict(BaseModel):
    claim_index: int
    verdict: Literal["supported", "unsupported"]
    reason: str


class JudgeOutput(BaseModel):
    verdicts: list[Verdict]


class Judge(Protocol):
    def judge(self, claims: list[dict]) -> tuple[list[Verdict], dict]: ...


class ClaudeJudge:
    def __init__(self, model: str, client=None):
        import anthropic

        self.model = model
        self.client = client or anthropic.Anthropic()

    def judge(self, claims: list[dict]) -> tuple[list[Verdict], dict]:
        """claims: [{"text": str, "sources": [source text, ...]}]"""
        if not claims:
            return [], {"input_tokens": 0, "output_tokens": 0}
        body = "\n\n".join(
            f'<claim index="{i}">\n<text>{c["text"]}</text>\n'
            + "".join(f"<source>{s}</source>\n" for s in c["sources"])
            + "</claim>"
            for i, c in enumerate(claims)
        )
        resp = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": body}],
            output_format=JudgeOutput,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        if resp.parsed_output is None:
            return [], usage
        return resp.parsed_output.verdicts, usage
