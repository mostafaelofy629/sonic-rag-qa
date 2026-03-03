from __future__ import annotations

from typing import List, Tuple

from sonic.config import Settings

try:
    from langchain_core.documents import Document
except Exception:  # pragma: no cover
    Document = object  # type: ignore


def retrieve_with_scores(vectorstore, query: str, settings: Settings) -> List[Tuple[Document, float]]:
    # Prefer MMR for diversity if available
    if settings.use_mmr and hasattr(vectorstore, "max_marginal_relevance_search_with_score"):
        return vectorstore.max_marginal_relevance_search_with_score(
            query,
            k=settings.top_k,
            fetch_k=max(20, settings.top_k * 3),
            lambda_mult=0.5,
        )

    # Fallback
    if hasattr(vectorstore, "similarity_search_with_score"):
        return vectorstore.similarity_search_with_score(query, k=settings.top_k)

    # Worst-case fallback (no scores)
    docs = vectorstore.similarity_search(query, k=settings.top_k)
    return [(d, float("nan")) for d in docs]


def should_abstain(results: List[Tuple[Document, float]], settings: Settings) -> bool:
    if not results:
        return True

    if settings.score_threshold < 0:
        return False  # disabled

    # NOTE: For FAISS, score is often a distance (lower is better).
    # Treat threshold as "max allowed distance". Tune empirically.
    best_score = results[0][1]
    try:
        return best_score > settings.score_threshold
    except Exception:
        return False
