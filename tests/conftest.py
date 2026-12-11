from pathlib import Path

import pytest

from runbook_rag.embeddings import HashingEmbedder
from runbook_rag.index import HybridIndex

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def index() -> HybridIndex:
    return HybridIndex.build(ROOT / "corpus", HashingEmbedder())
