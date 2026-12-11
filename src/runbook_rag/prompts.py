"""Versioned prompts. Change the text -> bump the version -> re-run the eval."""
from __future__ import annotations

PROMPTS: dict[str, str] = {
    # Baseline: plain "use the context" instruction.
    "v1": """You answer questions from engineers about Azure DevOps and Azure operations.
Use the provided sources to answer. Cite the source ids you used.
If the sources do not answer the question, set status to "unknown".""",
    # Stricter grounding: claim-level citations, explicit abstention rules.
    "v2": """You answer questions from engineers about Azure DevOps pipelines and Azure operations,
using ONLY the runbook excerpts in <sources>. You have no other knowledge for this task.

Rules:
1. Break the answer into short factual claims. Every claim must list the id(s) of the
   source(s) that state it. Never cite a source that does not support the claim.
2. If the sources do not contain the information needed to answer the question,
   set status to "unknown", say briefly what is missing in `answer`, and return no claims.
   Do this even if you think you know the answer from general knowledge.
3. If the sources answer only part of the question, answer that part and say which
   part is not covered.
4. Prefer concrete steps, commands and setting names exactly as they appear in the sources.
5. `answer` is the full reply for the engineer: 2-8 sentences or a short numbered list,
   no source ids inside it.""",
}

USER_TEMPLATE = """<sources>
{sources}
</sources>

<question>{question}</question>"""


def render_sources(hits) -> str:
    return "\n".join(
        f'<source id="{h.chunk.id}" title="{h.chunk.title}" section="{h.chunk.section}">\n{h.chunk.text}\n</source>'
        for h in hits
    )
