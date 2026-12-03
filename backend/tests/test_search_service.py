
import pytest

from app.services import search_service


class FakeEmbeddingService:

    def __init__(self):
        self.received_text = None

    def embed_text(self, text):
        self.received_text = text
        return [0.1, 0.2, 0.3]


class FakeVectorStore:

    def __init__(self):
        self.received_vector = None
        self.received_limit = None

    def search(self, query_vector, limit):
        self.received_vector = query_vector
        self.received_limit = limit

        return [
            {
                "chunk_id": "sample-id",
                "text": "Sample document content",
                "score": 0.95,
                "metadata": {
                    "filename": "sample.txt",
                    "page_number": 1,
                },
            }
        ]


def test_semantic_search(monkeypatch):
    embedding_service = FakeEmbeddingService()
    vector_store = FakeVectorStore()

    monkeypatch.setattr(
        search_service,
        "get_embedding_service",
        lambda: embedding_service,
    )

    monkeypatch.setattr(
        search_service,
        "get_vector_store",
        lambda: vector_store,
    )

    results = search_service.semantic_search(
        "  What technologies have I used?  ",
        limit=5,
    )

    assert embedding_service.received_text == (
        "What technologies have I used?"
    )

    assert vector_store.received_vector == [0.1, 0.2, 0.3]
    assert vector_store.received_limit == 5

    assert len(results) == 1
    assert results[0]["text"] == "Sample document content"


def test_empty_query_raises_error():
    with pytest.raises(ValueError):
        search_service.semantic_search("   ")


def test_invalid_limit_raises_error():
    with pytest.raises(ValueError):
        search_service.semantic_search(
            "What technologies have I used?",
            limit=0,
        )