
import pytest

from app.services import hybrid_search_service


class FakeBM25Service:

    def search(self, query, limit):
        return [
            {
                "chunk_id": "chunk-a",
                "text": "Content A",
                "score": 14.2,
                "metadata": {"filename": "resume.pdf"},
            },
            {
                "chunk_id": "chunk-c",
                "text": "Content C",
                "score": 9.3,
                "metadata": {"filename": "notes.txt"},
            },
        ]


def test_hybrid_search_combines_rankings(monkeypatch):

    vector_results = [
        {
            "chunk_id": "chunk-a",
            "text": "Content A",
            "score": 0.85,
            "metadata": {"filename": "resume.pdf"},
        },
        {
            "chunk_id": "chunk-b",
            "text": "Content B",
            "score": 0.75,
            "metadata": {"filename": "experience.pdf"},
        },
    ]

    monkeypatch.setattr(
        hybrid_search_service,
        "semantic_search",
        lambda query, limit: vector_results,
    )

    monkeypatch.setattr(
        hybrid_search_service,
        "get_bm25_service",
        lambda: FakeBM25Service(),
    )

    results = hybrid_search_service.hybrid_search(
        "What technologies did I use?",
        limit=5,
    )

    assert len(results) == 3

    # Chunk A ranks first in both retrieval methods.
    assert results[0]["chunk_id"] == "chunk-a"

    assert results[0]["vector_rank"] == 1
    assert results[0]["bm25_rank"] == 1

    assert results[0]["vector_score"] == 0.85
    assert results[0]["bm25_score"] == 14.2

    assert results[0]["rrf_score"] == pytest.approx(2 / 61)


def test_hybrid_search_rejects_empty_query():
    with pytest.raises(ValueError):
        hybrid_search_service.hybrid_search("   ")


def test_hybrid_search_rejects_invalid_limit():
    with pytest.raises(ValueError):
        hybrid_search_service.hybrid_search(
            "What technologies?",
            limit=0,
        )


def test_hybrid_search_rejects_invalid_candidate_limit():
    with pytest.raises(ValueError):
        hybrid_search_service.hybrid_search(
            "What technologies?",
            candidate_limit=0,
        )


def test_weighted_rrf_gives_bm25_higher_contribution(monkeypatch):

    vector_results = [
        {
            "chunk_id": "chunk-a",
            "text": "Content A",
            "score": 0.9,
            "metadata": {},
        },
        {
            "chunk_id": "chunk-b",
            "text": "Content B",
            "score": 0.8,
            "metadata": {},
        },
    ]

    monkeypatch.setattr(
        hybrid_search_service,
        "semantic_search",
        lambda query, limit: vector_results,
    )

    monkeypatch.setattr(
        hybrid_search_service,
        "get_bm25_service",
        lambda: FakeBM25Service(),
    )

    results = hybrid_search_service.hybrid_search(
        "What technologies did I use?",
        limit=3,
        vector_weight=1.0,
        bm25_weight=2.0,
    )

    assert results[0]["chunk_id"] == "chunk-a"

    assert results[0]["rrf_score"] == pytest.approx(3 / 61)
    assert results[1]["rrf_score"] == pytest.approx(2 / 62)
