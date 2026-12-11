from runbook_rag.embeddings import HashingEmbedder
from runbook_rag.index import HybridIndex, tokenize


def test_tokenize_keeps_error_codes():
    toks = tokenize("Fails with AADSTS7000222 and NU1301 using az aks --attach-acr")
    assert "aadsts7000222" in toks and "nu1301" in toks and "attach-acr" in toks


def test_exact_error_code_retrieval(index):
    hits = index.search("AADSTS7000222", k=3)
    assert hits[0].chunk.doc_id == "service-connection-secret-expired"


def test_save_load_roundtrip(index, tmp_path):
    index.save(tmp_path)
    loaded = HybridIndex.load(tmp_path, HashingEmbedder())
    q = "terraform state lock"
    assert [h.chunk.id for h in loaded.search(q)] == [h.chunk.id for h in index.search(q)]
