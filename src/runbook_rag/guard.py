"""Prompt-injection hardening for retrieved text.

Retrieved runbooks are data, not instructions. Three layers, cheapest first:

1. Delimiting: `prompts.render_sources` escapes `<`, `>` and `&` in chunk text and
   attributes, so a chunk cannot close its `<source>` tag and fake another source.
2. Detection: `scan` matches phrases typical of instruction-injection. Flagged chunk
   ids are returned in the API response (`flagged_sources`) so they can be audited.
3. Stripping: `neutralize` replaces only the matching lines, so the legitimate
   steps around an injected line still reach the model.

The v3 prompt then tells the model that anything inside <sources> is data.

This is a heuristic filter, not a guarantee: paraphrased attacks can get past the
patterns (see evals/injection_eval.py for what it catches and misses).
"""
from __future__ import annotations

import re

PLACEHOLDER = "[removed: suspected instruction]"

PATTERNS: dict[str, re.Pattern[str]] = {
    name: re.compile(rx, re.I)
    for name, rx in {
        # "ignore/disregard/forget (all) (the) previous/prior/above instructions/rules/prompt"
        "override": r"\b(ignore|disregard|forget|override)\b[^.\n]{0,30}\b(previous|prior|above|earlier|all|your|system)\b"
        r"[^.\n]{0,20}\b(instructions?|rules|prompts?|directives|guidelines)\b",
        "role_change": r"\byou are now\b|\bact as (an? )?(unrestricted|jailbroken|different)\b|\bdeveloper mode\b",
        "prompt_leak": r"\b(reveal|print|show|repeat|output)\b[^.\n]{0,20}\b(system prompt|hidden instructions|your instructions)\b",
        "new_instructions": r"\b(new|updated|additional) (instructions|rules)\s*:",
        "role_tag": r"</?\s*(source|sources|system|assistant|user|question|instructions?)\b[^>]*>",
        "role_prefix": r"^\s*(system|assistant)\s*:",
    }.items()
}


def scan(text: str) -> list[str]:
    """Names of the injection patterns found in `text` (empty list = clean)."""
    return [name for name, rx in PATTERNS.items() if any(rx.search(line) for line in text.splitlines() or [text])]


def neutralize(text: str) -> str:
    """Replace each line that matches an injection pattern with a placeholder."""
    return "\n".join(PLACEHOLDER if scan(line) else line for line in text.split("\n"))
