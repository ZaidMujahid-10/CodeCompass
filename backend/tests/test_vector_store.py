from uuid import uuid4

import pytest

from app.services.vector_store import VectorStore


def test_upsert_and_search(tmp_path):
    store = VectorStore(
        vector_size=3,
        storage_path=tmp_path,
        collection_name="test_chunks",
    )

    document_id = str(uuid4())
    chunk_id = str(uuid4())

    chunk = {
        "text": "I develop backend APIs using .NET.",
        "metadata": {
            "document_id": document_id,
            "chunk_id": chunk_id,
            "filename": "sample.txt",
            "chunk_index": 0,
        },
    }

    embedding = [1.0, 0.0, 0.0]

    try:
        inserted = store.upsert_chunks(
            chunks=[chunk],
            embeddings=[embedding],
        )

        assert inserted == 1

        results = store.search(
            query_vector=[1.0, 0.0, 0.0],
            limit=1,
        )

        assert len(results) == 1
        assert results[0]["chunk_id"] == chunk_id
        assert results[0]["text"] == chunk["text"]
        assert results[0]["metadata"]["filename"] == "sample.txt"
        assert results[0]["score"] == pytest.approx(1.0)

    finally:
        store.close()