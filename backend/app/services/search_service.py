
from typing import Any

from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store


def semantic_search(
    query: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """
    Search indexed documents using semantic similarity.

    1. Convert the query into an embedding.
    2. Search Qdrant using the query embedding.
    3. Return the most relevant document chunks.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")

    if limit <= 0:
        raise ValueError("Search limit must be greater than zero")

    embedding_service = get_embedding_service()
    vector_store = get_vector_store()

    query_embedding = embedding_service.embed_text(
        query.strip()
    )

    results = vector_store.search(
        query_vector=query_embedding,
        limit=limit,
    )

    return results