
from collections.abc import Sequence
from typing import Any


def _result_key(result: dict[str, Any]) -> tuple[str, int] | None:
    """Identify a result using its source filename and chunk index."""

    metadata = result.get("metadata", {})

    filename = metadata.get("filename")
    chunk_index = metadata.get("chunk_index")

    if filename is None or chunk_index is None:
        return None

    try:
        return str(filename), int(chunk_index)
    except (TypeError, ValueError):
        return None


def _relevant_keys(
    relevant_chunks: Sequence[dict[str, Any]],
) -> set[tuple[str, int]]:
    """Convert relevance labels into comparable chunk references."""

    keys = set()

    for reference in relevant_chunks:
        filename = reference.get("filename")
        chunk_index = reference.get("chunk_index")

        if filename is None or chunk_index is None:
            raise ValueError("Invalid relevant chunk reference")

        try:
            keys.add((str(filename), int(chunk_index)))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Relevant chunk index must be an integer"
            ) from exc

    return keys


def hit_rate_at_k(
    results: Sequence[dict[str, Any]],
    relevant_chunks: Sequence[dict[str, Any]],
    k: int = 5,
) -> float:
    """
    Return 1.0 if at least one relevant chunk appears
    within the top k results; otherwise return 0.0.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = _relevant_keys(relevant_chunks)

    if not relevant:
        raise ValueError("At least one relevant chunk is required")

    for result in results[:k]:
        if _result_key(result) in relevant:
            return 1.0

    return 0.0


def reciprocal_rank(
    results: Sequence[dict[str, Any]],
    relevant_chunks: Sequence[dict[str, Any]],
) -> float:
    """
    Return the reciprocal rank of the first relevant result.
    Returns zero when no relevant result is retrieved.
    """

    relevant = _relevant_keys(relevant_chunks)

    if not relevant:
        raise ValueError("At least one relevant chunk is required")

    for rank, result in enumerate(results, start=1):
        if _result_key(result) in relevant:
            return 1.0 / rank

    return 0.0