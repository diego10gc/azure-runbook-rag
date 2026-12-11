from runbook_rag.chunking import chunk_document, load_corpus, parse_markdown

SAMPLE = """---
id: demo
title: Demo runbook
tags: [a, b]
---
## Symptoms
It breaks.

## Fix
Do the thing.
"""


def test_frontmatter_and_sections():
    doc = parse_markdown(SAMPLE)
    assert doc.id == "demo" and doc.tags == ["a", "b"]
    chunks = chunk_document(doc)
    assert [c.section for c in chunks] == ["Symptoms", "Fix"]
    assert chunks[1].text.startswith("Demo runbook\n[Fix]")  # title travels with every chunk
    assert chunks[1].id == "demo#1"


def test_long_sections_split():
    body = "\n\n".join(f"para {i} " + "x" * 300 for i in range(10))
    doc = parse_markdown(f"---\nid: long\ntitle: L\n---\n## Fix\n{body}\n")
    assert len(chunk_document(doc, max_chars=1000)) > 1


def test_corpus_ids_unique():
    from tests.conftest import ROOT

    docs = load_corpus(ROOT / "corpus")
    assert len(docs) >= 20
    assert len({d.id for d in docs}) == len(docs)
