
import json
from pathlib import Path
from typing import Any, Callable

from app.services.bm25_service import get_bm25_service
from app.services.hybrid_search_service import hybrid_search
from app.services.reranker_service import get_reranker_service
from app.services.retrieval_metrics import (
    hit_rate_at_k,
    reciprocal_rank,
)
from app.services.search_service import semantic_search


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "evaluation"
    / "datasets"
    / "retrieval_eval.json"
)


def load_evaluation_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> list[dict[str, Any]]:
    """Load and validate the retrieval evaluation dataset."""

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}"
        )

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Evaluation dataset must be a non-empty list")

    for index, item in enumerate(dataset):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("query"), str)
            or not item["query"].strip()
            or not isinstance(item.get("relevant_chunks"), list)
            or not item["relevant_chunks"]
        ):
            raise ValueError(
                f"Invalid evaluation entry at index {index}"
            )

    return dataset


def evaluate_retrieval_strategies(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    k: int = 5,
    candidate_limit: int = 50,
) -> dict[str, Any]:
    """
    Evaluate vector, BM25, hybrid and hybrid-reranked retrieval.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if candidate_limit < k:
        raise ValueError(
            "candidate_limit must be greater than or equal to k"
        )

    dataset = load_evaluation_dataset(dataset_path)

    bm25_service = get_bm25_service()

    reranker = None

    def retrieve_vector(query: str):
        return semantic_search(query, limit=k)

    def retrieve_bm25(query: str):
        return bm25_service.search(query, limit=k)

    def retrieve_hybrid(query: str):
        return hybrid_search(
            query,
            limit=k,
            candidate_limit=candidate_limit,
        )

    def retrieve_hybrid_reranked(query: str):
        nonlocal reranker

        candidates = hybrid_search(
            query,
            limit=candidate_limit,
            candidate_limit=candidate_limit,
        )

        if reranker is None:
            reranker = get_reranker_service()

        return reranker.rerank(
            query=query,
            candidates=candidates,
            limit=k,
        )

    def retrieve_weighted_hybrid(query: str):
        return hybrid_search(
            query,
            limit=k,
            candidate_limit=candidate_limit,
            vector_weight=1.0,
            bm25_weight=2.0,
        )

    def retrieve_weighted_hybrid_reranked(query: str):
        nonlocal reranker

        candidates = hybrid_search(
            query,
            limit=candidate_limit,
            candidate_limit=candidate_limit,
            vector_weight=1.0,
            bm25_weight=2.0,
        )

        return reranker.rerank(
            query=query,
            candidates=candidates,
            limit=k,
        )

    strategies: dict[str, Callable] = {
        "vector": retrieve_vector,
        "bm25": retrieve_bm25,
        "hybrid": retrieve_hybrid,
        "hybrid_reranked": retrieve_hybrid_reranked,
        "weighted_hybrid": retrieve_weighted_hybrid,
        "weighted_hybrid_reranked": retrieve_weighted_hybrid_reranked,
    }

    report = {
        "dataset_size": len(dataset),
        "k": k,
        "candidate_limit": candidate_limit,
        "strategies": {},
    }

    for strategy_name, retrieve in strategies.items():

        query_results = []

        for item in dataset:
            results = retrieve(item["query"])
            relevant = item["relevant_chunks"]

            query_results.append(
                {
                    "query_id": item.get("query_id"),
                    "query": item["query"],
                    "hit_rate": hit_rate_at_k(
                        results,
                        relevant,
                        k=k,
                    ),
                    "reciprocal_rank": reciprocal_rank(
                        results,
                        relevant,
                    ),
                }
            )

        total_queries = len(query_results)

        average_hit_rate = sum(
            item["hit_rate"] for item in query_results
        ) / total_queries

        mrr = sum(
            item["reciprocal_rank"] for item in query_results
        ) / total_queries

        report["strategies"][strategy_name] = {
            "hit_rate_at_k": round(average_hit_rate, 4),
            "mrr": round(mrr, 4),
            "per_query": query_results,
        }

    return report