from collections import defaultdict
from collections.abc import Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Fuse multiple ranked document-ID lists using Reciprocal Rank Fusion (RRF)."""
    if k < 0:
        raise ValueError("Smoothing constant k must be non-negative.")

    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank_idx, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank_idx)

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)
