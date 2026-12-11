"""Build the index:  python -m runbook_rag.ingest corpus/ --out index/ [--embedder hashing]"""
from __future__ import annotations

import argparse
import time

from .config import get_settings
from .embeddings import get_embedder
from .index import HybridIndex


def main(argv: list[str] | None = None) -> None:
    s = get_settings()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", nargs="?", default="corpus")
    p.add_argument("--out", default=s.index_dir)
    p.add_argument("--embedder", default=s.embedder)
    a = p.parse_args(argv)
    t0 = time.perf_counter()
    idx = HybridIndex.build(a.corpus, get_embedder(a.embedder))
    idx.save(a.out)
    docs = len({c.doc_id for c in idx.chunks})
    print(f"indexed {docs} docs / {len(idx.chunks)} chunks with {idx.embedder.name} in {time.perf_counter() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
