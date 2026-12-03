
import pytest

from app.services import reranker_service


class FakeCrossEncoder:

    def __init__(self, model_name):
        self.model_name = model_name

    def predict(
        self,
        pairs,
        batch_size,
        show_progress_bar,
        convert_to_numpy,
    ):
        assert len(pairs) == 3

        # Scores correspond to the input pair order.
        return [0.2, 0.9, 0.5]


def test_reranker_sorts_candidates_by_score(monkeypatch):

    monkeypatch.setattr(
        reranker_service,
        "CrossEncoder",
        FakeCrossEncoder,
    )

    reranker = reranker_service.CrossEncoderReranker(
        model_name="test-model"
    )

    candidates = [
        {
            "chunk_id": "chunk-a",
            "text": "Content A",
            "rrf_score": 0.03,
        },
        {
            "chunk_id": "chunk-b",
            "text": "Content B",
            "rrf_score": 0.02,
        },
        {
            "chunk_id": "chunk-c",
            "text": "Content C",
            "rrf_score": 0.01,
        },
    ]

    results = reranker.rerank(
        query="Find relevant content",
        candidates=candidates,
        limit=3,
    )

    assert [item["chunk_id"] for item in results] == [
        "chunk-b",
        "chunk-c",
        "chunk-a",
    ]

    assert results[0]["reranker_score"] == 0.9

    # Original RRF information should be preserved.
    assert results[0]["rrf_score"] == 0.02


def test_reranker_returns_empty_for_no_candidates(monkeypatch):

    monkeypatch.setattr(
        reranker_service,
        "CrossEncoder",
        FakeCrossEncoder,
    )

    reranker = reranker_service.CrossEncoderReranker(
        model_name="test-model"
    )

    results = reranker.rerank(
        query="Find relevant content",
        candidates=[],
    )

    assert results == []


def test_reranker_rejects_empty_query(monkeypatch):

    monkeypatch.setattr(
        reranker_service,
        "CrossEncoder",
        FakeCrossEncoder,
    )

    reranker = reranker_service.CrossEncoderReranker(
        model_name="test-model"
    )

    with pytest.raises(ValueError):
        reranker.rerank("", [{"text": "Sample content"}])


def test_reranker_rejects_invalid_limit(monkeypatch):

    monkeypatch.setattr(
        reranker_service,
        "CrossEncoder",
        FakeCrossEncoder,
    )

    reranker = reranker_service.CrossEncoderReranker(
        model_name="test-model"
    )

    with pytest.raises(ValueError):
        reranker.rerank(
            "Sample query",
            [{"text": "Sample content"}],
            limit=0,
        )