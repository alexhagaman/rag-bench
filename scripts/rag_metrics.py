import re
import math
from collections import defaultdict
from collections.abc import Sequence

STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


def tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return [t for t in cleaned.split() if t and t not in STOP_WORDS]


def chunk_text(text: str, size: int = 220, overlap: int = 40) -> list[str]:
    """Split text into sentence-aware chunks with character overlap."""
    safe_size = max(40, size)
    safe_overlap = min(max(0, overlap), safe_size - 10)
    units = re.split(r"\n\n+|(?<=[.!?])\s+", text.strip())

    chunks: list[str] = []
    buf = ""
    for unit in units:
        candidate = f"{buf} {unit}".strip() if buf else unit
        if len(candidate) > safe_size and buf:
            chunks.append(buf)
            tail = buf[-safe_overlap:].lstrip() if safe_overlap > 0 else ""
            buf = f"{tail} {unit}".strip() if tail else unit
        else:
            buf = candidate
    if buf:
        chunks.append(buf)
    return chunks


def bm25_search(
    query: str,
    chunks: Sequence[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, float]]:
    """Rank chunk indices by BM25 score descending."""
    docs = [tokenize(c) for c in chunks]
    n_docs = max(len(docs), 1)
    avgdl = sum(len(d) for d in docs) / n_docs or 1.0

    df: dict[str, int] = defaultdict(int)
    for tokens in docs:
        for term in set(tokens):
            df[term] += 1

    q_terms = tokenize(query)
    scored: list[tuple[int, float]] = []
    for idx, tokens in enumerate(docs):
        dl = len(tokens) or 1
        tf: dict[str, int] = defaultdict(int)
        for t in tokens:
            tf[t] += 1

        score = 0.0
        for term in q_terms:
            n = df.get(term, 0)
            if not n:
                continue
            idf = math.log(1.0 + (n_docs - n + 0.5) / (n + 0.5))
            freq = tf.get(term, 0)
            score += idf * (
                (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / avgdl)))
            )
        scored.append((idx, score))

    return sorted(scored, key=lambda item: item[1], reverse=True)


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


def recall_at_k(ranked_doc_ids: Sequence[str], relevant_id: str, k: int = 3) -> float:
    return 1.0 if relevant_id in ranked_doc_ids[:k] else 0.0


def mean_reciprocal_rank(runs: Sequence[tuple[Sequence[str], str]]) -> float:
    if not runs:
        return 0.0
    total = 0.0
    for ranked_doc_ids, relevant_id in runs:
        if relevant_id in ranked_doc_ids:
            total += 1.0 / (list(ranked_doc_ids).index(relevant_id) + 1)
    return round(total / len(runs), 4)
