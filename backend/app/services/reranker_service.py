
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder


DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


class CrossEncoderReranker:
    """
    Re-ranks retrieved document chunks using a Cross-Encoder.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
    ):
        print(f"Loading reranker model: {model_name}")

        self.model = CrossEncoder(model_name)

        print("Reranker model loaded.")

    def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        limit: int | None = 5,
        batch_size: int = 16,
    ) -> list[dict[str, Any]]:
        """
        Score query-document pairs and return candidates
        sorted by Cross-Encoder relevance.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Reranking query cannot be empty")

        if limit is not None and limit <= 0:
            raise ValueError("Reranking limit must be greater than zero")

        if batch_size <= 0:
            raise ValueError("Batch size must be greater than zero")

        if not candidates:
            return []

        query = query.strip()

        pairs = []

        for index, candidate in enumerate(candidates):
            text = candidate.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Invalid candidate text at index {index}"
                )

            pairs.append((query, text))

        scores = self.model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        if len(scores) != len(candidates):
            raise RuntimeError(
                "Reranker returned an unexpected number of scores"
            )

        reranked_results = []

        for candidate, score in zip(candidates, scores):
            result = dict(candidate)

            score_value = float(
                score.item() if hasattr(score, "item") else score
            )

            result["reranker_score"] = score_value

            reranked_results.append(result)

        reranked_results.sort(
            key=lambda result: result["reranker_score"],
            reverse=True,
        )

        if limit is not None:
            return reranked_results[:limit]

        return reranked_results


@lru_cache(maxsize=1)
def get_reranker_service() -> CrossEncoderReranker:
    """
    Return a shared Cross-Encoder instance.
    """
    return CrossEncoderReranker()