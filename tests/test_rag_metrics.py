from scripts.rag_metrics import reciprocal_rank_fusion


def test_reciprocal_rank_fusion_orders_consensus_first():
    bm25 = ["doc_a", "doc_b", "doc_c"]
    dense = ["doc_b", "doc_a", "doc_d"]
    fused = reciprocal_rank_fusion([bm25, dense], k=60)
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {"doc_a", "doc_b"}
    assert fused[0][1] == fused[1][1]
