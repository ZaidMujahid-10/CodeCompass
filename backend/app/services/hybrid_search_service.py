
from typing import Any

from app.services.bm25_service import get_bm25_service
from app.services.search_service import semantic_search


def hybrid_search(
    query: str,
    limit: int = 5,
    candidate_limit: int = 20,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """
    Combine vector search and BM25 rankings using
    Reciprocal Rank Fusion (RRF).
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")

    if limit <= 0:
        raise ValueError("Search limit must be greater than zero")

    if candidate_limit <= 0:
        raise ValueError("Candidate limit must be greater than zero")

    if rrf_k <= 0:
        raise ValueError("RRF constant must be greater than zero")

    query = query.strip()

    # Retrieve candidates independently from both methods.
    vector_results = semantic_search(
        query,
        limit=candidate_limit,
    )

    bm25_results = get_bm25_service().search(
        query,
        limit=candidate_limit,
    )

    fused_results: dict[str, dict[str, Any]] = {}

    retrieval_lists = {
        "vector": vector_results,
        "bm25": bm25_results,
    }

    for method, results in retrieval_lists.items():
        for rank, result in enumerate(results, start=1):
            chunk_id = result.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    f"Missing chunk_id in {method} search result"
                )

            candidate = fused_results.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "text": result["text"],
                    "metadata": result.get("metadata", {}),
                    "rrf_score": 0.0,
                    "vector_score": None,
                    "bm25_score": None,
                    "vector_rank": None,
                    "bm25_rank": None,
                },
            )

            # Add this method's reciprocal rank contribution.
            candidate["rrf_score"] += 1.0 / (rrf_k + rank)

            candidate[f"{method}_rank"] = rank
            candidate[f"{method}_score"] = float(result["score"])

    ranked_results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )

    return ranked_results[:limit]