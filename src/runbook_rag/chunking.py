"""Heading-aware Markdown chunking.

Each runbook is split on `## ` sections; long sections are split again on
paragraph boundaries. Every chunk keeps the document title and section name as a
prefix, so a chunk such as "Fix" still says which problem it fixes.
"""
from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

FRONTMATTER = re.compile(r"^---\n(.*?)\n---\n", re.S)


class Document(BaseModel):
    id: str
    title: str
    tags: list[str] = []
    body: str
    path: str = ""


class Chunk(BaseModel):
    id: str  # "<doc_id>#<n>"
    doc_id: str
    title: str
    section: str
    text: str  # what the model sees and what is embedded

    @property
    def citation(self) -> str:
        return f"{self.doc_id} > {self.section}"


def parse_markdown(text: str, path: str = "") -> Document:
    meta: dict[str, object] = {}
    m = FRONTMATTER.match(text)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                v = v.strip()
                if v.startswith("[") and v.endswith("]"):
                    meta[k.strip()] = [t.strip() for t in v[1:-1].split(",") if t.strip()]
                else:
                    meta[k.strip()] = v
        text = text[m.end():]
    doc_id = str(meta.get("id") or Path(path).stem)
    return Document(
        id=doc_id,
        title=str(meta.get("title") or doc_id),
        tags=list(meta.get("tags") or []),  # type: ignore[arg-type]
        body=text.strip(),
        path=path,
    )


def load_corpus(folder: str | Path) -> list[Document]:
    files = sorted(Path(folder).glob("*.md"))
    return [parse_markdown(f.read_text(encoding="utf-8"), str(f)) for f in files if f.name.lower() != "readme.md"]


def _split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) + 2 > max_chars:
            parts.append(cur)
            cur = para
        else:
            cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


def chunk_document(doc: Document, max_chars: int = 1200) -> list[Chunk]:
    sections: list[tuple[str, str]] = []
    current, buf = "Overview", []
    for line in doc.body.splitlines():
        if line.startswith("## "):
            if "".join(buf).strip():
                sections.append((current, "\n".join(buf).strip()))
            current, buf = line[3:].strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((current, "\n".join(buf).strip()))

    chunks: list[Chunk] = []
    for section, body in sections:
        for piece in _split_long(body, max_chars):
            n = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc.id}#{n}",
                    doc_id=doc.id,
                    title=doc.title,
                    section=section,
                    text=f"{doc.title}\n[{section}]\n{piece}",
                )
            )
    return chunks
