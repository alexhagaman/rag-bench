from scripts.package_corpus import package_directory
from scripts.rag_metrics import (
    bm25_search,
    chunk_text,
    mean_reciprocal_rank,
    recall_at_k,
    reciprocal_rank_fusion,
)


def test_bm25_and_eval_metrics():
    chunks = chunk_text(
        "MLflow tracks model versions. CUPED reduces A/B variance.", size=45, overlap=10
    )
    ranked = bm25_search("MLflow model", chunks)
    assert ranked[0][0] == 0
    assert recall_at_k(["d1", "d2"], "d2", k=2) == 1.0
    assert mean_reciprocal_rank([(["d2", "d1"], "d1")]) == 0.5


def test_reciprocal_rank_fusion_orders_consensus_first():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=60)
    assert {doc for doc, _ in fused[:2]} == {"a", "b"}


def test_package_directory(tmp_path):
    (tmp_path / "notes.md").write_text("# Title\nHello RAG", encoding="utf-8")
    docs = package_directory(tmp_path)
    assert len(docs) == 1
    assert docs[0]["id"] == "notes"
